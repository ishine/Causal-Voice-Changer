"""Distil ContentVec into the causal streaming encoder.

    uv run python -m causalvc.encoder.train --name enc-la2 --lookahead 2 --device cuda:0

The teacher sees the clean crop; the student sees the same crop (with a random
gain) and must reproduce the teacher's features causally.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from causalvc.augment import add_noise, degrade, low_background
from causalvc.encoder import pauses as pz
from causalvc.encoder.model import HOP, SR, StreamingEncoder

ROOT = Path(__file__).resolve().parents[2]
TEACHER_CANDIDATES = (
    ROOT / "weights" / "contentvec",
    Path("/mnt/ssd/Applio-3.7.1/rvc/models/embedders/contentvec"),
)
TEACHER = str(next((p for p in TEACHER_CANDIDATES if p.is_dir()), TEACHER_CANDIDATES[-1]))
EXPRESSIVE_TAGS = (
    "nonverbal_", "interjection_", "emo_amazement", "emo_extasy", "emo_fear",
    "emo_pain", "emo_anger", "emo_sadness", "emo_relief", "highpitch", "lowpitch", "whisper",
)


def _worker_init(_: int) -> None:
    torch.set_num_threads(1)


class Crops(torch.utils.data.Dataset):
    """Random fixed-length crops resampled to 16 kHz across mixed-rate datasets (LibriTTS, VCTK, EARS)."""

    def __init__(self, files: list[str], seconds: float, pitch_aug: bool = False):
        self.files, self.seconds, self.n, self.pitch_aug = files, seconds, int(seconds * SR), pitch_aug
        self.ears = [p for p in files if "/ears/" in p.replace("\\", "/")]
        self.vctk = [p for p in files if "/vctk/" in p.replace("\\", "/")]
        self.other = [p for p in files if "/ears/" not in p.replace("\\", "/") and "/vctk/" not in p.replace("\\", "/")]
        self.expressive = [p for p in files if any(t in Path(p).stem for t in EXPRESSIVE_TAGS)]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> torch.Tensor:
        r = random.random()
        pool = None
        if self.expressive and r < 0.22:
            pool = self.expressive
        elif self.ears and self.other and r < 0.50:
            pool = self.ears
        elif self.vctk and self.other and r < 0.70:
            pool = self.vctk
        alpha = 1.0
        if self.pitch_aug and random.random() < 0.25:
            st = random.choice([-7, -5, -3, 2, 4, 6, 8, 10, 12])
            alpha = 2.0 ** (st / 12.0)
        for _ in range(20):
            path = random.choice(pool) if pool else self.files[i]
            info = sf.info(path)
            eff_sr = max(6400, int(round(info.samplerate * alpha / 100.0)) * 100)
            want = int(self.seconds * eff_sr)
            if info.frames >= want // 2:
                start = random.randint(0, max(0, info.frames - want))
                wav, _ = sf.read(path, start=start, frames=want, dtype="float32", always_2d=True)
                x = torch.from_numpy(wav[:, 0])
                if eff_sr != SR:
                    x = torchaudio.functional.resample(x, eff_sr, SR)
                if len(x) < self.n:
                    x = F.pad(x, (0, self.n - len(x)))
                return x[: self.n]
            i = random.randrange(len(self.files))
        raise RuntimeError("no file long enough")


def load_teacher(device: str, teacher_path: str | None = None):
    from transformers import HubertModel

    src = teacher_path or str(next((p for p in TEACHER_CANDIDATES if p.is_dir()), TEACHER))
    return HubertModel.from_pretrained(src).to(device).eval().requires_grad_(False)


@torch.no_grad()
def teacher_features(teacher, wav16: torch.Tensor, hop: int = 320) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=wav16.is_cuda):
        if hop == 320:
            return teacher(wav16).last_hidden_state.float()
        # 100 Hz (10 ms) targets in ContentVec's exact space: pad by one 10 ms hop on each side so frame t is
        # centred on [160*t - 160 .. 160*t + 240] (~5 ms), matching StreamingEncoder's 10 ms frame clock.
        w_pad = F.pad(wav16, (160, 160))
        even = teacher(w_pad).last_hidden_state
        odd = teacher(w_pad[:, 160:]).last_hidden_state
        m = min(even.shape[1], odd.shape[1])
        return torch.stack([even[:, :m], odd[:, :m]], dim=2).flatten(1, 2)[:, : wav16.shape[1] // 160].float()


def distill_loss(pred: torch.Tensor, target: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """pred step t is trained on target frame t - k."""
    n = min(pred.shape[1] - k, target.shape[1])
    p, y = pred[:, k : k + n].float(), target[:, :n].float()
    cos = F.cosine_similarity(p, y, dim=-1).mean()
    return F.l1_loss(p, y) + (1 - cos), cos


@torch.no_grad()
def severe(wav16: torch.Tensor) -> torch.Tensor:
    """[B, N] at 16 kHz -> heavily damaged: other people talking behind a quarter of the crops (from the same batch),
    short knocks and clicks on 40%, degrade() with loud noise and a strong echo, and hum, rumble or a fan 10-25 dB under
    half. The kind of mic input that costs the most words."""
    if wav16.shape[0] >= 4:
        rms = lambda x: x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-5)  # noqa: E731
        talk = sum(wav16.roll(k, 0) / rms(wav16.roll(k, 0)) for k in (1, 2, 3))
        u = torch.rand(wav16.shape[0], 2, 1, device=wav16.device)
        wav16 = wav16 + talk / rms(talk) * rms(wav16) * 10 ** (-(8 + 17 * u[:, 0]) / 20) * (u[:, 1] < 0.25)
    wav16 = add_noise(wav16, share=0.4, silent=0.0, sr=SR)[0]
    out = degrade(wav16, noise_db=(3, 20), room_db=(-10, 0), room_s=(0.2, 0.9))
    b, n = out.shape
    rms = out.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-5)
    hum = torch.stack([low_background(n, sr=SR, device=out.device) for _ in range(b)])
    level = 10 ** (-torch.empty(b, 1, device=out.device).uniform_(10, 25) / 20) * (torch.rand(b, 1, device=out.device) < 0.5)
    return out + hum * rms * level


@torch.no_grad()
def evaluate(model, teacher, files: list[str], device: str, degraded=False, frozen=None, window: int | None = None) -> float:
    """Mean cosine to the target features: the teacher's, or `frozen`'s (at its full look-back), on the clean file.
    degraded: False, True (degrade()) or "severe". window: the student's look-back in frames (default its whole one)."""
    model.eval()
    full = model.window
    if window is not None:
        model.window = min(int(window), full)
    cos = []
    hop = getattr(model, "hop", 320)
    state, py_state = (torch.get_rng_state(), torch.cuda.get_rng_state_all()), random.getstate()
    torch.manual_seed(1)  # the same degradations at every evaluation
    random.seed(1)
    for path in files:
        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        x = torchaudio.functional.resample(torch.from_numpy(wav[:, 0]).to(device)[None], sr, SR)
        if x.shape[-1] < 1600:
            continue
        y = frozen.encode(x) if frozen is not None else teacher_features(teacher, x, hop=hop)
        p = model.encode((severe(x) if degraded == "severe" else degrade(x)) if degraded else x)
        n = min(p.shape[1], y.shape[1])
        cos.append(F.cosine_similarity(p[:, :n], y[:, :n], dim=-1).mean().item())
    model.window = full
    model.train()
    torch.set_rng_state(state[0])  # training goes on with fresh damage, not a replay from the seed
    torch.cuda.set_rng_state_all(state[1])
    random.setstate(py_state)
    return float(np.mean(cos))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train", nargs="+", default=["data/raw/libritts_r/LibriTTS_R/train-clean-100"])
    ap.add_argument("--valid", default="data/raw/libritts_r/LibriTTS_R/test-clean")
    ap.add_argument("--out", default="runs/models")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--hop", type=int, default=320, choices=[160, 320], help="320: 50 Hz (20 ms); 160: 100 Hz (10 ms)")
    ap.add_argument("--window", type=int, default=150, help="frames of left context attention may use")
    ap.add_argument("--lookahead", type=int, default=2)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--augment", action="store_true", help="degrade the student's input like a real microphone")
    ap.add_argument("--pitch-aug", action="store_true", help="pitch-shift 25%% of crops (-7 to +12 semitones) from native rate")
    ap.add_argument("--teacher", help="path to ContentVec teacher folder")
    ap.add_argument("--init", help="encoder.pt to start from (weights only)")
    ap.add_argument("--self-teacher", action="store_true", help="with --init: the target is a frozen copy of that encoder "
                    "on the clean crop instead of ContentVec, so what it says about clean audio (which existing voices "
                    "were trained on) stays the same and only how it hears poor audio changes")
    ap.add_argument("--severe", type=float, default=0.0, help="with --augment: this share of the degraded crops gets heavier "
                    "damage (other voices, knocks, noise 3-20 dB under, echo -10..0 dB, hum)")
    ap.add_argument("--anchor", help="with --self-teacher: the frozen teacher's weights, if not --init's (e.g. start from a "
                    "fine-tuned encoder but keep the one voices were built on as the target, so drift does not stack)")
    ap.add_argument("--pauses", type=float, default=0.0, help="with --self-teacher: this share of crops has a pause -> word "
                    "onset whose pause is swapped for one the app produces (zeros, RNNoise, a gate, quiet noise, an empty "
                    "history); the word must read as after the natural pause (ADR 0012)")
    ap.add_argument("--sample-window", action="store_true", help="train each batch with a sampled attention look-back "
                    "(0.5 s half the time, as the app runs; 1.8 s a quarter; in between the rest), the target at the same")
    ap.add_argument("--full-target", action="store_true", help="with --sample-window: the frozen target always looks back "
                    "its whole window, so a short look-back learns to hear what the full one does (ADR 0014)")
    ap.add_argument("--resume", action="store_true", help="continue from the last saved weights (optimizer state is rebuilt)")
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    files = sorted(
        str(p)
        for d in args.train
        if Path(d).exists()
        for p in Path(d).rglob("*")
        if p.suffix == ".wav" or p.name.endswith("_mic1.flac")
    )
    valid = sorted(str(p) for p in Path(args.valid).rglob("*.wav"))
    random.Random(0).shuffle(valid)
    valid = valid[:200]
    assert not (args.pauses or args.sample_window or args.anchor or args.full_target) or args.self_teacher, \
        "these need --self-teacher"
    data = Crops(files, args.seconds, pitch_aug=args.pitch_aug)
    if args.pauses > 0:
        data = pz.PauseMix(data, args.pauses)
    loader = torch.utils.data.DataLoader(
        data, batch_size=args.batch, shuffle=True, drop_last=True,
        num_workers=args.workers, persistent_workers=True, worker_init_fn=_worker_init,
    )
    dev = args.device
    teacher = None if args.self_teacher else load_teacher(dev, args.teacher)
    cfg = {
        "dim": args.dim,
        "layers": args.layers,
        "lookahead": args.lookahead,
        **({"hop": args.hop} if args.hop != 320 else {}),
        **({"window": args.window} if args.window != 150 else {}),
    }
    model = StreamingEncoder(**cfg).to(dev)
    print(f"{len(files)} files, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params (hop={args.hop})", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    warm = min(2000, max(200, args.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + np.cos(np.pi * min(s / args.steps, 1.0))))
    )
    step, t0, log = 0, time.time(), []
    if args.resume and (out / "encoder.pt").exists():
        ck = torch.load(out / "encoder.pt", map_location=dev, weights_only=True)
        model.load_state_dict(ck["model"])
        step, log = ck["step"], json.loads((out / "log.json").read_text())
        for _ in range(step):
            sched.step()
        print(f"resumed at step {step}", flush=True)
    elif args.init:
        model.load_state_dict(torch.load(args.init, map_location=dev, weights_only=True)["model"])
        print(f"initialised from {args.init}", flush=True)
    frozen = None
    if args.self_teacher:
        assert args.init, "--self-teacher needs --init: the frozen copy of it is the teacher"
        frozen = StreamingEncoder(**cfg).to(dev).eval().requires_grad_(False)
        frozen.load_state_dict(torch.load(args.anchor or args.init, map_location=dev, weights_only=True)["model"])
    pause_valid = []
    if args.pauses > 0:
        pause_valid = pz.eval_set(sorted(str(p) for p in Path(args.valid).rglob("*.wav")), count=60)
        print(f"{len(pause_valid)} pause -> word crops for evaluation", flush=True)
    start = step
    while step < args.steps:
        for batch in loader:
            wav, rn, onset, pause = batch if args.pauses > 0 else (batch, None, None, None)
            wav16 = wav.to(dev, non_blocking=True)
            wav16 = wav16[:, : HOP * (wav16.shape[1] // HOP)]
            win = pz.sample_window() if args.sample_window else None
            if frozen is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    target = frozen(wav16, window=None if args.full_target else win).float()  # its own steps: no shift
            else:
                target = teacher_features(teacher, wav16, hop=args.hop)
            gain = torch.empty(wav16.shape[0], 1, device=dev).uniform_(-12, 3)
            inp16 = wav16
            if args.augment:
                deg = degrade(wav16)
                if args.severe > 0:
                    deg = torch.where(torch.rand(wav16.shape[0], 1, device=dev) < args.severe, severe(wav16), deg)
                keep_clean = (torch.rand(wav16.shape[0], 1, device=dev) < 0.35).float()
                inp16 = keep_clean * wav16 + (1.0 - keep_clean) * deg
            first = None
            if args.pauses > 0:
                rn16 = rn.to(dev, non_blocking=True)[:, : wav16.shape[1]]
                ps, first, r0, r1, kind = pz.pause_student(wav16, rn16, onset, pause)
                inp16 = torch.where((onset >= 0).to(dev)[:, None], ps, inp16)  # pause crops: no other damage
                first = first if bool((first > 0).any()) else None
            inp16 = inp16 * 10 ** (gain / 20)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(inp16, window=win, start=first)
            if args.pauses > 0:
                w_nat, w_self, w_word = pz.pause_weights(pred.shape[1], onset, r0, r1, kind, dev, ahead=args.lookahead)
                l_nat, c_nat = pz.frame_loss(pred, target)
                n = l_nat.shape[1]
                w_nat, w_self, w_word = w_nat[:, :n], w_self[:, :n], w_word[:, :n]
                rows = (w_self.sum(1) > 0).nonzero()[:, 0]  # crops whose replaced pause learns from its own input
                total = (l_nat * w_nat).sum()
                if len(rows):
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        own = frozen(inp16[rows], window=None if args.full_target else win,
                                     start=None if first is None else first[rows]).float()
                    l_self, _ = pz.frame_loss(pred[rows], own)
                    total = total + (l_self * w_self[rows]).sum()
                loss = total / (w_nat + w_self).sum().clamp_min(1e-6)
                cos = pz.mean_by(c_nat, (w_nat > 0).float())
                word_cos = pz.mean_by(c_nat, w_word)
            else:
                loss, cos = distill_loss(pred, target, 0 if frozen is not None else args.lookahead)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 250 == 0:
                print(f"step {step} loss {loss.item():.4f} cos {cos.item():.4f} "
                      + (f"word {word_cos.item():.4f} " if args.pauses > 0 else "")
                      + f"{(step - start) / (time.time() - t0):.1f} it/s", flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                v = evaluate(model, teacher, valid, dev, frozen=frozen)
                vd = evaluate(model, teacher, valid, dev, degraded=True, frozen=frozen)
                vs = evaluate(model, teacher, valid, dev, degraded="severe", frozen=frozen) if args.severe > 0 else 0.0
                entry = {"step": step, "valid_cos": v, "valid_cos_degraded": vd, "valid_cos_severe": vs}
                if args.sample_window:
                    entry["valid_cos_w50"] = evaluate(model, teacher, valid, dev, frozen=frozen, window=50)
                    entry["valid_cos_w100"] = evaluate(model, teacher, valid, dev, frozen=frozen, window=100)
                if pause_valid:
                    for w in (50, 180):
                        entry[f"pauses_{w}"] = pz.pause_eval(model, frozen, pause_valid, dev, window=w)
                log.append(entry)
                print(f"== step {step} valid cos {v:.4f} degraded {vd:.4f} severe {vs:.4f}"
                      + (f" | look-back 0.5 s {entry['valid_cos_w50']:.4f} 1.0 s {entry['valid_cos_w100']:.4f}"
                         if args.sample_window else ""), flush=True)
                for w in (50, 180) if pause_valid else ():
                    print(f"   after a pause, look-back {w / 100:.1f} s: "
                          + " ".join(f"{k} {c:.4f}" for k, c in entry[f"pauses_{w}"].items()), flush=True)
                torch.save({"model": model.state_dict(), "cfg": cfg, "step": step}, out / "encoder.pt")
                (out / "log.json").write_text(json.dumps(log, indent=1))
            if step >= args.steps:
                break


if __name__ == "__main__":
    main()
