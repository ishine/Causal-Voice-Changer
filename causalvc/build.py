"""Build a voice from a folder (or one file) of the target's speech.

    PYTHONPATH=$PWD .venv/bin/python -m causalvc.build --name Kira --audio /path/to/audio

Fine-tunes a base decoder on that audio alone and writes
a voice at every checkpoint, as one self-contained file that can be copied to
another machine: runs/models/voice-NAME/voices/NAME-STEPs.cvc (also installed in
--app-models/NAME/NAME-STEPs.cvc when given), so NAME-1000s, NAME-2000s and so on can be
compared. The audio needs no preparation: any sample rate, any length, pauses left in.

Ctrl-C (or a terminate signal) saves a checkpoint before stopping, and running
the same command again resumes from it. --restart starts over instead.
--base takes a run folder, or the name of a folder under custom-base/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if sys.platform != "win32":  # PyTorch supports this only on Linux
    # Let the CUDA allocator grow its blocks instead of keeping fixed ones: a build at batch 16 on a
    # 16 GB card otherwise loses a few hundred MB to fragmentation and runs out with the desktop's share
    # taken. Set before torch is imported; a value the user set themselves is kept.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASES = ("runs/models/v4ft-wide",)  # a locally trained v4.5, else the downloaded one
LOCAL_BASES: dict[str, tuple[str, ...]] = {
    "v4": ("runs/models/dec-s8-100hz-v4",),
    "v4-aa": ("runs/models/dec-s16-100hz-v5-aa3-hi4k",),
}
BASE_ALIASES: dict[str, str] = {
    "v5": "v4-aa",
    "v4.5": "default",  # v4.5 was an opt-in base before it became the default
}
CUSTOM = ROOT / "custom-base"


def bases() -> dict[str, Path]:
    """Bases a voice can start from: default, optional official bases (e.g. v4), then custom-base/ folders."""
    from causalvc.weights import PRETRAINED_BASES, base_folder

    local = next((ROOT / b for b in DEFAULT_BASES if (ROOT / b / "last.pt").is_file()), None)
    found = {"default": local if local is not None else base_folder()}
    for name in PRETRAINED_BASES:
        loc = next((ROOT / b for b in LOCAL_BASES.get(name, ()) if (ROOT / b / "last.pt").is_file()), None)
        found[name] = loc if loc is not None else base_folder(name)
    if CUSTOM.is_dir():
        for d in sorted(CUSTOM.iterdir()):
            if (d / "last.pt").is_file() and (d / "args.json").is_file():
                found[d.name] = d
    return found


#: New v4.5 voices at least this high (median F0 of the training audio) smooth the decoder's first upsampler. There the
#: ripple's sidebands, 100 Hz either side of each harmonic, fall between the harmonics as grain, and the test builds
#: lost it with no cost; on a low voice (83 Hz) they fall next to the neighbouring harmonics, and builds with the
#: smoothing lost a little clarity (phone errors +1.1 points in two seeds). Between the two is untested.
UP0_BOX_MIN_HZ = 150.0


def voice_pitch(audio: str, device: str, seconds: float = 120.0) -> float | None:
    """The median pitch (Hz) of the voiced speech in up to `seconds` of the training audio (None: none found, or it
    could not be measured; a build goes on either way)."""
    try:
        return _voice_pitch(audio, device, seconds)
    except Exception as error:  # noqa: BLE001 - the build decides without it
        print(f"could not measure the voice's pitch ({error})", flush=True)
        return None


def _voice_pitch(audio: str, device: str, seconds: float) -> float | None:
    import random

    import soundfile as sf
    import torch
    import torchaudio

    from causalvc.index import audio_files
    from causalvc.pitch import Rmvpe

    files = audio_files(audio)
    random.Random(0).shuffle(files)  # a capped measure then spans the whole set
    rmvpe, voiced, left = Rmvpe(device), [], int(seconds * 16000)
    with torch.no_grad():
        for path in files:
            if left <= 0:
                break
            try:
                info = sf.info(str(path))
            except Exception:  # noqa: BLE001 - one unreadable file (a "._" metadata file, say) is skipped, as training does
                continue
            step = int(30 * info.samplerate)
            for start in range(0, info.frames, step):
                if left <= 0:
                    break
                wav, sr = sf.read(str(path), dtype="float32", start=start, frames=step, always_2d=True)
                x = torch.from_numpy(wav[:, 0]).to(device)  # the channel training reads
                x = torchaudio.functional.resample(x, sr, 16000)[:left]
                left -= len(x)
                if len(x) >= 1600:
                    f0 = rmvpe(x[None])[0]
                    voiced.append(f0[f0 > 0].float().cpu())
    found = torch.cat(voiced) if voiced else torch.zeros(0)
    return float(found.median()) if found.numel() >= 100 else None  # about a second of voiced speech


def up0_box_default(base: dict, pitch: float | None = None) -> int:
    """The moving average a build puts on the decoder's first upsampler (--up0-box), from the base's args and the
    voice's `pitch` (voice_pitch; None: unknown): the base's own when it has one, else one hop's worth on a v4.5 base
    (its transposed conv leaves a 100 Hz ripple that comes out as grain) for a voice from UP0_BOX_MIN_HZ up, else
    none (v5's first upsampler has no ripple; v4 is left as it was)."""
    from causalvc.upgrades import stage0_ripple

    if base.get("up0_box"):
        return int(base["up0_box"])
    high = pitch is None or pitch >= UP0_BOX_MIN_HZ
    return int((base.get("rates") or [10, 6, 4, 2])[0]) if stage0_ripple(base) and high else 0


def up0_box_choice(chosen: int | None, base: dict, resume_cfg: dict | None, pitch_of) -> tuple[int, int]:
    """The --up0-box a build trains with and the recipe its voices record. `chosen` (--up0-box) when given; a
    half-trained voice (`resume_cfg`: its checkpoint's cfg) carries on as it began, and one that began before builds
    smoothed the first upsampler but is high enough to gain from it records the recipe before that (the app still
    offers the rebuild) and is told how to get it; else up0_box_default for the voice's pitch (`pitch_of()`, measured
    only on a v4.5 base)."""
    from causalvc.upgrades import LESS_GRAIN_RECIPE, RECIPE

    if chosen is not None:
        return chosen, RECIPE
    if resume_cfg is not None:
        up0_box = int(resume_cfg.get("up0_box") or 0)
        if not up0_box and up0_box_default(base) and up0_box_default(base, pitch_of()):
            print("this voice started before builds smoothed the decoder's first upsampler and carries on without it; "
                  "start over (--restart) to rebuild it with less grain", flush=True)
            return 0, LESS_GRAIN_RECIPE - 1
        return up0_box, RECIPE
    pitch = pitch_of() if up0_box_default(base) else None
    up0_box = up0_box_default(base, pitch)
    if pitch is not None:
        print(f"the voice's pitch: {pitch:.0f} Hz ({'with' if up0_box else 'without'} first-upsampler smoothing)", flush=True)
    return up0_box, RECIPE


def resolve_base(value: str) -> Path:
    from causalvc.weights import PRETRAINED_BASES, base_folder, ensure_base

    value = BASE_ALIASES.get(value, value)
    known = bases()
    path = known.get(value) or Path(value)
    if value == "default" and (path == base_folder() or not (path / "last.pt").is_file()):
        path = ensure_base()  # checked against today's default, so an older download is replaced (and kept as its own base)
    elif value in PRETRAINED_BASES and not ((path / "last.pt").is_file() and (path / "args.json").is_file()):
        path = ensure_base(value)
    if not (path / "last.pt").is_file() or not (path / "args.json").is_file():
        raise SystemExit(f"base '{value}' not found: expected last.pt and args.json in {path} (known bases: {', '.join(known)})")
    return path


def checkpoint_info(run_dir: Path) -> tuple[int, dict] | None:
    """Step and decoder options of the run's last checkpoint, or None when there is none to resume."""
    import torch

    last = run_dir / "last.pt"
    if not last.is_file():
        return None
    try:
        ck = torch.load(last, map_location="cpu", weights_only=True)
        return int(ck["step"]), dict(ck.get("cfg") or {})
    except Exception:
        return None


def _arch(options: dict) -> tuple:
    """The decoder's shape and filters from a base's args.json or a checkpoint's cfg, comparable between the two
    (a cfg names only what is not the default)."""
    def num(k):
        v = options.get(k)
        return None if v in (None, False, 0) else v

    return (
        *(bool(options.get(k)) for k in ("antialias", "snake", "silu", "steady_breath", "aa_ups_only", "expressive", "aper")),
        *(num(k) for k in ("aa_ups_keep_hz", "aa_ups_min_hz", "aa_res_min_hz", "aa_ups_taps", "channels", "dim", "bands")),
        None if options.get("aa_filter") in (None, 1) else options.get("aa_filter"),
        None if options.get("rates") in (None, [10, 6, 4, 2]) else list(options["rates"]),
        options.get("vocoder") == "spec",
    )


def base_for_resume(value: str, cfg: dict) -> Path:
    """The base a half-trained voice carries on from: the chosen one when it matches the checkpoint's decoder, else
    a base already here that does (the default base changed since the voice started, say), else the chosen one.
    Only the last downloads anything."""
    want = _arch(cfg)
    known = bases()
    chosen = known.get(BASE_ALIASES.get(value, value)) or Path(value)

    def matches(path: Path) -> bool:
        args = path / "args.json"
        return (path / "last.pt").is_file() and args.is_file() and _arch(json.loads(args.read_text())) == want

    if not cfg:
        return resolve_base(value)
    if matches(chosen):
        return chosen
    for name, path in known.items():
        if matches(path):
            print(f"this voice started on another base than '{value}'; resuming on {name} ({path})", flush=True)
            return path
    path = resolve_base(value)
    if not matches(path):
        print(f"warning: this voice started on a base unlike '{value}', and no such base is here; resuming anyway", flush=True)
    return path


def make_index(run_dir: Path, encoder: str, audio: str, device: str) -> None:
    """The voice's index (causalvc.index) in run_dir/index.pt, made once; every checkpoint's .cvc
    carries it. A voice without one still works (its Index slider just does nothing)."""
    target = run_dir / "index.pt"
    if target.is_file():
        return
    try:
        import torch

        from causalvc.index import build
        from causalvc.infer import load_encoder

        print("making the voice's index", flush=True)
        enc = load_encoder(str(ROOT / encoder) if not Path(encoder).is_absolute() else encoder, device)
        data = build(enc, audio, device)
        del enc
        torch.cuda.empty_cache()
        run_dir.mkdir(parents=True, exist_ok=True)
        target.with_suffix(".part").write_bytes(data)
        target.with_suffix(".part").replace(target)
    except Exception as error:  # noqa: BLE001 - the voice itself matters more than its index
        print(f"no index for this voice ({error})", flush=True)


def make_tone_ref(run_dir: Path, audio: str, device: str) -> None:
    """The voice's average tone (causalvc.stream.tone_reference) in run_dir/tone_ref.json, measured once; every
    checkpoint's decoder carries it, and the runtime's tone lift aims at it."""
    target = run_dir / "tone_ref.json"
    if target.is_file():
        return
    try:
        import torch

        from causalvc.stream import tone_reference

        print("measuring the voice's tone", flush=True)
        ref = tone_reference(audio, device)
        torch.cuda.empty_cache()
        if ref is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(ref), encoding="utf-8")
    except Exception as error:  # noqa: BLE001 - without it the runtime falls back to its studio tone
        print(f"no tone reference for this voice ({error})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--audio", required=True, help="folder or file of the target voice")
    ap.add_argument("--base", default="default", help="'default', a folder name under custom-base/, or a path to a base run")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--save-every", type=int, default=0, help="steps between checkpoints (default: a quarter of --steps)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--restart", action="store_true", help="ignore an existing checkpoint for this name and start over")
    ap.add_argument("--perturb", type=float, default=0.0, help="experimental: see causalvc.decoder.train")
    ap.add_argument("--exc", help="override base excitation mode (default: bandlimit when base is full, else base's)")
    ap.add_argument("--smooth-in", default=None, help="override base input smoothing (default: cp when base has none)")
    ap.add_argument("--index-bank", type=int, default=0, help="content frames kept for index-aware training (default 0 on voice builds)")
    ap.add_argument("--energy-loss", type=float, default=0.0, help="experimental: see causalvc.decoder.train")
    ap.add_argument("--tilt-loss", type=float, default=None, help="per-vowel spectral balance loss (see causalvc.decoder.train); default: the base's")
    ap.add_argument("--h-smooth", type=float, default=None, help="smoother held vowels (see causalvc.decoder.train); default: the base's")
    ap.add_argument("--seed", type=int, default=None, help="fixed crop order, for builds compared with each other")
    ap.add_argument("--up0-box", type=int, default=None, help="moving average on the decoder's first upsampler (see "
                    "causalvc.decoder.train --up0-box; 0: none); default: the base's, else one hop on a v4.5 base")
    ap.add_argument("--ps-loudness", action=argparse.BooleanOptionalAction, default=None, help="train on pitch-synchronous loudness, as conversion uses (default: on; --no-ps-loudness for the old plain 10 ms RMS)")
    ap.add_argument("--decorr", type=float, default=0.0, help="experimental: see causalvc.decoder.train")
    ap.add_argument("--noise-aug", type=float, default=0.0, help="experimental: see causalvc.decoder.train")
    ap.add_argument("--colour-aug", type=float, default=0.0, help="share of inputs given a random microphone colour (the training window uses 0.5); see causalvc.decoder.train")
    ap.add_argument("--base-reg", type=float, default=None, help="L2-SP anchor weight toward base shared layers (default: 25 on expressive bases, else 0)")
    ap.add_argument("--ema", type=float, default=0.0, help="save a moving average of the decoder's weights (the training window uses 0.999); see causalvc.decoder.train")
    ap.add_argument("--bf16", action="store_true", help="train in bfloat16, about 1.5x faster at the same quality (the training window always passes it); see causalvc.decoder.train")
    ap.add_argument("--run", help="run folder name under runs/models (default voice-NAME)")
    ap.add_argument("--app-models", help="a realtime app's models folder to register the voice in (the bundled app's is realtime/models)")
    a = ap.parse_args()

    if not Path(a.audio).exists():
        raise SystemExit(f"audio not found: {a.audio}")
    run = a.run or f"voice-{a.name}"
    run_dir = ROOT / "runs/models" / run
    resume = None if a.restart else checkpoint_info(run_dir)
    if resume is not None and resume[0] >= a.steps:
        print(f"{run} is already trained to step {resume[0]}; raise --steps to continue or pass --restart", flush=True)
        return
    base_dir = resolve_base(a.base) if resume is None else base_for_resume(a.base, resume[1])
    base = json.loads((base_dir / "args.json").read_text())
    if a.up0_box and (a.up0_box < 0 or base.get("snake") or base.get("silu") or base.get("vocoder") == "spec"):
        raise SystemExit("--up0-box is for a base whose first upsampler is a plain transposed conv (v4.5, v4), not this one")

    def beside(name: str, fallback: str) -> str:
        """A file shipped inside the base folder, if it is there; otherwise the path the base was trained with."""
        own = base_dir / name
        if not own.is_file():
            return fallback
        own = own.resolve()
        return str(own.relative_to(ROOT)) if own.is_relative_to(ROOT) else str(own)

    encoder = beside("encoder.pt", base["encoder"])
    pitch_own = beside("pitch.pt", "")

    def register(step: int, decoder: Path) -> None:
        """Turn one checkpoint into a voice of its own, NAME-STEPs.cvc: one file that needs nothing else from this machine."""
        from causalvc.upgrades import build_record
        from causalvc.voice import export_cvc, install, own_parts, voice_folder

        label = f"{a.name}-{step}s"
        tone_ref = run_dir / "tone_ref.json"
        if tone_ref.is_file():  # the voice's own tone, for the runtime's tone lift
            import torch

            ck = torch.load(decoder, map_location="cpu", weights_only=True)
            ck["tone_ref"] = json.loads(tone_ref.read_text(encoding="utf-8"))
            torch.save(ck, decoder)
        index = run_dir / "index.pt"
        parts = own_parts({"encoder": encoder, **({"pitch": pitch_own} if pitch_own else {})}, [base_dir, ROOT], decoder)
        made = export_cvc(decoder, a.name, run_dir / "voices" / f"{label}.cvc", label,
                          index.read_bytes() if index.is_file() else None, parts=parts, build=build_record(recipe))
        decoder.unlink(missing_ok=True)  # the voice's own copy (this voice only) replaces the checkpoint's
        if a.app_models:
            install(made, voice_folder(Path(a.app_models), a.name) / made.name)  # the same file, in the voice changer's folder for this voice
        print(f"voice {label} ready: {made}" + (f" (installed in {voice_folder(Path(a.app_models), a.name)})" if a.app_models else ""), flush=True)

    done = None if resume is None else resume[0]
    if done:
        print(f"resuming {run} from step {done}", flush=True)
    index_bank = max(0, a.index_bank)
    exc = a.exc or ("bandlimit" if base.get("exc", "full") == "full" else base["exc"])
    smooth_in = (base.get("smooth_in") or "cp") if a.smooth_in is None else a.smooth_in
    argv = ["--name", run, "--encoder", encoder,
            "--disc", str(base["disc"]), "--bands", str(base["bands"]), "--lookahead", str(base["lookahead"]),
            "--channels", str(base["channels"]), "--dim", str(base["dim"]), "--exc", exc,
            "--batch", str(a.batch), "--lr", "1e-4", "--stft-loss", "20", "--steps", str(a.steps),
            "--save-every", str(a.save_every or max(1, a.steps // 4)), "--device", a.device,
            "--voice", f"{a.name}={a.audio}", "--only", a.name, "--index-bank", str(index_bank),
            "--perturb", str(a.perturb), "--energy-loss", str(a.energy_loss), "--decorr", str(a.decorr), "--noise-aug", str(a.noise_aug)]
    argv += ["--resume"] if done else ["--init", str(base_dir / "last.pt")]
    argv += ["--rates", *(str(r) for r in base["rates"])] if base.get("rates") else []
    argv += ["--antialias"] if base.get("antialias") else []
    argv += ["--snake"] if base.get("snake") else []
    argv += ["--silu"] if base.get("silu") else []
    argv += ["--aa-filter", str(base["aa_filter"])] if base.get("aa_filter", 1) != 1 else []
    argv += ["--aa-ups-only"] if base.get("aa_ups_only") else []
    argv += ["--aa-res-min-hz", str(base["aa_res_min_hz"])] if base.get("aa_res_min_hz") else []
    argv += ["--aa-ups-min-hz", str(base["aa_ups_min_hz"])] if base.get("aa_ups_min_hz") else []
    # The base's own filter, also on v4.5: the app tightens it when it loads the voice (causalvc.decoder.filters).
    # Training with the tighter one lets the stage after it refill the band it cuts, mirror images included.
    keep, taps = base.get("aa_ups_keep_hz") or 0, base.get("aa_ups_taps") or 0
    argv += ["--aa-ups-keep-hz", str(keep)] if keep else []
    argv += ["--aa-ups-taps", str(taps)] if taps else []
    up0_box, recipe = up0_box_choice(a.up0_box, base, None if resume is None else resume[1],
                                     lambda: voice_pitch(a.audio, a.device))
    argv += ["--up0-box", str(up0_box)] if up0_box else []
    argv += ["--seed", str(a.seed)] if a.seed is not None else []
    argv += ["--vocoder", "spec", "--spec-ch", str(base["spec_ch"]), "--spec-blocks", str(base["spec_blocks"]), "--spec-sr", str(base.get("spec_sr", 48000)),
                                      "--spec-lifter-ms", str(base.get("spec_lifter_ms", 0.0)),
                                      "--spec-minphase-ms", str(base.get("spec_minphase_ms", 0.0)),
                                      "--spec-causal-ms", str(base.get("spec_causal_ms", 0.0))] if base.get("vocoder") == "spec" else []
    argv += ["--soft-act", str(base["soft_act"])] if base.get("soft_act") else []
    argv += ["--glide-next"] if base.get("glide_next") else ["--glide"] if base.get("glide") else []
    argv += ["--smooth-in", smooth_in] if smooth_in else []
    argv += ["--tone", str(base["tone"])] if base.get("tone") else []
    argv += ["--expressive"] if base.get("expressive") else []
    tilt = base.get("tilt_loss", 0.0) if a.tilt_loss is None else a.tilt_loss
    argv += ["--tilt-loss", str(tilt)] if tilt else []
    h_smooth = base.get("h_smooth", 0.0) if a.h_smooth is None else a.h_smooth
    argv += ["--h-smooth", str(h_smooth)] if h_smooth else []
    argv += ["--ps-loudness"] if a.ps_loudness is not False else []  # what conversion uses (ADR 0002)
    argv += ["--aper"] if base.get("aper") else []
    breathy = base.get("aper") or base.get("vowel_breath")  # bases whose vowels were asked for fresh noise
    argv += ["--vowel-breath"] if base.get("vowel_breath") and a.decorr else []  # it rides on --decorr's second render
    argv += ["--breath-from", str(base["breath_from"])] if breathy and base.get("breath_from", 4000.0) != 4000.0 else []
    argv += ["--breath-bands", base["breath_bands"]] if base.get("aper") and base.get("breath_bands", "coarse") != "coarse" else []
    argv += ["--breath-cap", str(base["breath_cap"])] if breathy and base.get("breath_cap") and a.decorr else []  # needs --decorr
    argv += ["--crossfade"] if base.get("aper") and base.get("crossfade") else []
    argv += ["--steady-breath"] if base.get("aper") and base.get("steady_breath") else []  # else the voice follows the input's breath
    argv += ["--breath-flat", str(base["breath_flat"])] if breathy and base.get("breath_flat") and a.decorr else []
    base_reg = (25.0 if base.get("expressive") else 0.0) if a.base_reg is None else a.base_reg
    argv += ["--base-reg", str(base_reg)] if base_reg > 0 else []
    argv += ["--bf16"] if a.bf16 else []
    argv += ["--colour-aug", str(a.colour_aug)] if a.colour_aug else []
    argv += ["--s-aug", str(base["s_aug"])] if base.get("s_aug") else []  # else the voice re-learns the input's "s" level
    argv += ["--ema", str(a.ema)] if a.ema else []
    make_index(run_dir, encoder, a.audio, a.device)
    make_tone_ref(run_dir, a.audio, a.device)
    from causalvc.decoder import train

    sys.argv = [sys.argv[0], *argv]
    train.main(on_save=register)


if __name__ == "__main__":
    main()
