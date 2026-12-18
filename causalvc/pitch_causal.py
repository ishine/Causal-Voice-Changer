"""Causal pitch tracker, distilled from RMVPE.

Same output convention as `causalvc.pitch.Rmvpe` (100 frames per second, frame j
centred on sample 160 * j, 0 Hz where unvoiced), but each frame is final after
a fixed delay: half the 64 ms analysis window (32 ms) plus `lookahead` frames
of 10 ms. With the default of 2 that is 52 ms, inside the content encoder's
own delay, so it adds nothing to the total.

    uv run python -m causalvc.pitch_causal --name pitch-la2 --device cuda:1
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

HOP = 160


class Block(nn.Module):
    def __init__(self, dim: int, k: int, dilation: int):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.dw = nn.Conv1d(dim, dim, k, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.fc1, self.fc2 = nn.Linear(dim, 3 * dim), nn.Linear(3 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, C, T]
        y = self.dw(F.pad(x, (self.pad, 0))).transpose(1, 2)
        return x + self.fc2(F.gelu(self.fc1(self.norm(y)))).transpose(1, 2)


class CausalPitch(nn.Module):
    def __init__(self, dim: int = 256, blocks: int = 8, lookahead: int = 2, n_mels: int = 128, threshold: float = 0.03):
        super().__init__()
        self.lookahead, self.thr = lookahead, threshold
        self.mel = torchaudio.transforms.MelSpectrogram(
            16000, n_fft=1024, hop_length=HOP, n_mels=n_mels, f_min=30, f_max=8000,
            center=True, pad_mode="constant", power=1.0,
        )
        self.inp = nn.Conv1d(n_mels, dim, 3)
        self.blocks = nn.ModuleList(Block(dim, 7, 2 ** (i % 3)) for i in range(blocks))
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.head = nn.Linear(2 * dim, 360)
        cents = 20 * torch.arange(360, dtype=torch.float32) + 1997.3794084376191
        self.register_buffer("cents", F.pad(cents, (4, 4)), persistent=False)

    def forward(self, wav16: torch.Tensor) -> torch.Tensor:
        """[B, N] -> salience logits [B, N // 160 + 1, 360]; step t is frame t - lookahead."""
        with torch.autocast(wav16.device.type, enabled=False):
            m = torch.log(self.mel(wav16.float()).clamp_min(1e-5))
        x = self.inp(F.pad(m, (2, 0)))
        for b in self.blocks:
            x = b(x)
        x = x.transpose(1, 2)
        return self.head(torch.cat([x, self.gru(x)[0]], dim=-1))

    def logits(self, wav16: torch.Tensor) -> torch.Tensor:
        """Whole-signal logits aligned with RMVPE's frames (what streaming would produce)."""
        k = self.lookahead
        return self.forward(F.pad(wav16, (0, k * HOP)))[:, k:]

    def decode_with_voicing(self, sal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        from causalvc.pitch import voicing_from_peak

        peak, centre = sal.max(dim=-1)
        idx = centre[..., None] + torch.arange(9, device=sal.device)
        local = F.pad(sal, (4, 4)).gather(-1, idx)
        cents = (local * self.cents[idx]).sum(-1) / local.sum(-1).clamp_min(1e-9)
        f0 = 10.0 * 2.0 ** (cents / 1200.0)
        return torch.where(peak > self.thr, f0, torch.zeros_like(f0)), voicing_from_peak(peak, self.thr)

    def decode(self, sal: torch.Tensor) -> torch.Tensor:
        return self.decode_with_voicing(sal)[0]

    @torch.no_grad()
    def pitch_and_voicing(self, wav16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.decode_with_voicing(torch.sigmoid(self.logits(wav16).float()))

    @torch.no_grad()
    def __call__(self, wav16: torch.Tensor) -> torch.Tensor:
        if self.training:
            return self.forward(wav16)
        return self.decode(torch.sigmoid(self.logits(wav16).float()))


def load_pitch(path: str, device: str) -> CausalPitch:
    from causalvc.voice import open_part

    ck = torch.load(open_part(path), map_location="cpu", weights_only=True)
    m = CausalPitch(**ck["cfg"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval().requires_grad_(False)


def agreement(f_s: torch.Tensor, f_t: torch.Tensor) -> dict[str, float]:
    """Student against teacher: pitch accuracy where both voiced, and voicing errors."""
    vs, vt = f_s > 0, f_t > 0
    both = vs & vt
    cents = 1200 * torch.log2(f_s[both] / f_t[both]).abs()
    return {
        "rpa50": (cents < 50).float().mean().item(), "rpa20": (cents < 20).float().mean().item(),
        "octave": (cents > 550).float().mean().item(), "vuv_err": (vs != vt).float().mean().item(),
    }


def _worker_init(_: int) -> None:
    torch.set_num_threads(1)


class Crops(torch.utils.data.Dataset):
    def __init__(self, files: list[str], seconds: float, pitch_aug: bool = False):
        self.files, self.seconds, self.pitch_aug = files, seconds, pitch_aug

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> torch.Tensor:
        n = int(self.seconds * 16000)
        path = self.files[i]
        info = sf.info(path)
        # Pitch-shift upward/downward by resampling directly from native rate (24-48 kHz) so sub-50 Hz vocal fry
        # (down to ~32 Hz) and high pitches (up to ~1400 Hz) are both densely covered without Nyquist aliasing.
        alpha = 1.0
        if self.pitch_aug and random.random() < 0.50:
            st = random.choice([-9, -7, -5, -3, -2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
            alpha = 2.0 ** (st / 12.0)
        eff_sr = max(6400, int(round(info.samplerate * alpha / 100.0)) * 100)
        want = int(self.seconds * eff_sr)
        start = random.randint(0, max(0, info.frames - want))
        wav, _ = sf.read(path, start=start, frames=want, dtype="float32", always_2d=True)
        wav = torch.from_numpy(wav[:, 0])
        if eff_sr != 16000:
            wav = torchaudio.functional.resample(wav, eff_sr, 16000)
        return F.pad(wav, (0, max(0, n - len(wav))))[:n]


@torch.no_grad()
def noisy(wav: torch.Tensor, degrade_share: float, hum_share: float) -> torch.Tensor:
    """[B, N] at 16 kHz -> what the student hears: `degrade_share` of the crops through degrade(), and `hum_share`
    with a low background 10-30 dB under the crop's level (after any pitch shift, so hum stays at 50-60 Hz)."""
    from causalvc.augment import degrade, low_background

    b, n = wav.shape
    out = wav
    if degrade_share > 0:
        pick = torch.rand(b, 1, device=wav.device) < degrade_share
        out = torch.where(pick, degrade(wav), wav)
    if hum_share > 0:
        level = out.pow(2).mean(1, keepdim=True).sqrt() * 10 ** (-torch.empty(b, 1, device=wav.device).uniform_(10, 30) / 20)
        bg = torch.stack([low_background(n, sr=16000, device=wav.device) if random.random() < hum_share
                          else torch.zeros(n, device=wav.device) for _ in range(b)])
        out = out + bg * level
    return out


@torch.no_grad()
def creak_set(teacher, grafter, files: list[str], device: str) -> list[tuple]:
    """Held-out creak on held-out speech, the same at every evaluation: [(wav, clean pitch, mask, slow, clean wav)]."""
    out, rng = [], random.Random(0)
    for path in files:
        w, sr = sf.read(path, dtype="float32", always_2d=True)
        x = torchaudio.functional.resample(torch.from_numpy(w[: 12 * sr, 0].copy()).to(device)[None], sr, 16000)
        f0 = teacher(x)
        for slow in (False, True, "own"):
            y, m = grafter(x, f0, [0], slow=slow, rng=rng)
            if m.any():
                out.append((y, f0[0], m[0], slow, x) if slow != "own" else (y, f0[0], grafter.rate[0], slow, x))
    return out


def pulse_salience(hz: torch.Tensor, cents: torch.Tensor) -> torch.Tensor:
    """[B, T] pulse rates -> [B, T, bins]: a 25-cent bump at each rate, nothing for rates below the lowest bin."""
    c = 1200.0 * torch.log2(hz.clamp_min(1.0) / 10.0)
    grid = cents[4:-4] if cents.shape[0] == 368 else cents
    return 0.8 * torch.exp(-((grid - c[..., None]) ** 2) / (2 * 25.0**2)) * (hz > 0)[..., None]


@torch.no_grad()
def creak_agreement(model, pairs: list[tuple]) -> dict[str, float]:
    """On creak near the voice's pitch: frames called voiced, and within 100 cents of the clean speech. On slow fry,
    from 40 ms in: frames put within 100 cents of the clean speech's pitch, which the fry doesn't have (a held pitch)."""
    got = {False: [], True: [], "own": []}
    for y, f0, m, slow, _ in pairs:
        f = model(y)[0]
        n = min(len(f), len(f0))
        if slow == "own":  # creak with its own steady rate, over 3 st from the clean pitch: followed, or the clean pitch held
            f, t, r = f[:n], f0[:n], m[:n]
            st = lambda a, b: (12 * torch.log2(a.clamp_min(1.0) / b.clamp_min(1.0))).abs()  # noqa: E731
            k = (r > 0) & (t > 0) & (st(r, t) > 3)
            got[slow].append(torch.stack([((f > 0) & (st(f, r) < 1))[k].float(), ((f > 0) & (st(f, t) < 1))[k].float()]))
            continue
        f, t, m = f[:n], f0[:n], m[:n] & (f0[:n] > 0)
        near = (1200 * torch.log2(f.clamp_min(1.0) / t.clamp_min(1.0))).abs() < 100
        if slow:
            m = m & F.pad(m, (3, 0))[:-3]
        got[slow].append(torch.stack([(f > 0)[m].float(), ((f > 0) & near)[m].float()]))
    fast, slow, own = (torch.cat(got[k], 1).mean(1) if got[k] else torch.zeros(2) for k in (False, True, "own"))
    return {"own_followed": own[0].item(), "own_held": own[1].item(), "creak_voiced": fast[0].item(), "creak_rpa100": fast[1].item(), "slow_held": slow[1].item()}


def main() -> None:
    from causalvc.pitch import Rmvpe

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train", nargs="+", default=[
        "data/raw/libritts_r/LibriTTS_R/train-clean-100", "data/raw/libritts_r/LibriTTS_R/train-clean-360",
        "data/raw/vctk/wav48_silence_trimmed", "data/raw/ears",
    ])
    ap.add_argument("--valid", default="data/raw/libritts_r/LibriTTS_R/test-clean")
    ap.add_argument("--out", default="runs/models")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--lookahead", type=int, default=2)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--init", help="pitch.pt checkpoint to fine-tune from")
    ap.add_argument("--pitch-aug", action="store_true", help="augment crops up to +14 semitones so >500 Hz pitches track cleanly")
    ap.add_argument("--degrade", type=float, default=0.0, help="share of crops heard through causalvc.augment.degrade (mic tone, "
                    "low-pass, room echo, background noise, clipping) while the teacher hears them clean, so the tracker "
                    "reports the clean voice's pitch and voicing through a poor mic or room")
    ap.add_argument("--hum", type=float, default=0.0, help="share of crops with low background (rumble, mains hum, fan tone; "
                    "causalvc.augment.low_background) 10-30 dB under the speech, teacher still clean (hum is not voice)")
    ap.add_argument("--creak", type=float, default=0.0, help="share of crops with real vocal fry put onto them (causalvc.creak) "
                    "before any other damage, the teacher still hearing the clean crop, so the tracker stays with a creaky voice")
    ap.add_argument("--creak-slow", type=float, default=0.2, help="with --creak: share of crops with fry under 60 pulses a "
                    "second; the teacher hears it too, so the tracker doesn't learn to hold a pitch that isn't there")
    ap.add_argument("--creak-bank", default="runs/creak/bank.pt", help="made by python -m causalvc.creak")
    ap.add_argument("--holes", type=float, default=0.0, help="share of crops with short closures (40-100 ms, nearly silent) "
                    "labelled unvoiced, so the pitch isn't carried across a real silence")
    ap.add_argument("--gaps", action="store_true", help="where the teacher loses the pitch inside creak the clean speech already has, "
                    "label it with the pitch carried across from its sides (creak.lost_creak)")
    ap.add_argument("--gaps-vowel", type=float, help="with --gaps: only gaps that keep the vowel's band within this many dB of its loud level")
    ap.add_argument("--ema", type=float, default=0.0, help="keep and save a running average of the weights with this decay")
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    files = sorted(str(p) for d in args.train if Path(d).exists() for p in Path(d).rglob("*") if p.suffix == ".wav" or p.name.endswith("_mic1.flac"))
    valid = sorted(str(p) for p in Path(args.valid).rglob("*.wav"))
    random.Random(0).shuffle(valid)
    valid = valid[:200]
    dev = args.device
    teacher = Rmvpe(dev)
    cfg = {"dim": args.dim, "blocks": args.blocks, "lookahead": args.lookahead}
    model = CausalPitch(**cfg).to(dev)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=dev, weights_only=True)["model"])
        print(f"initialised from {args.init}", flush=True)
    print(f"{len(files)} files, {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / 1000, 0.5 * (1 + np.cos(np.pi * min(s / args.steps, 1.0))))
    )
    loader = torch.utils.data.DataLoader(
        Crops(files, args.seconds, pitch_aug=args.pitch_aug), batch_size=args.batch, shuffle=True, drop_last=True,
        num_workers=args.workers, persistent_workers=True, worker_init_fn=_worker_init,
    )
    k, step, t0, log = args.lookahead, 0, time.time(), []
    ema = copy.deepcopy(model).eval().requires_grad_(False) if args.ema > 0 else None
    if args.creak > 0:
        from causalvc import creak as ck

        grafter = ck.Grafter(args.creak_bank, dev)
        creak_valid = creak_set(teacher, ck.Grafter(args.creak_bank, dev, "valid"), valid[:100], dev)
        model.eval()
        print("== before training " + " ".join(f"{a} {b:.4f}" for a, b in creak_agreement(model, creak_valid).items()), flush=True)
        model.train()
        grafted, filled = [0, 0], 0
    while step < args.steps:
        for wav in loader:
            wav = wav.to(dev, non_blocking=True)
            wav = wav * 10 ** (torch.empty(wav.shape[0], 1, device=dev).uniform_(-20, 3) / 20)
            hole = None
            if args.holes > 0:
                from causalvc.creak import holes

                wav, hole = holes(wav, args.holes)
            target = teacher.salience(wav)  # always the clean crop
            if hole is not None:
                target = target * ~hole[:, : target.shape[1], None]
            heard, weight = wav, None
            if args.creak > 0:
                with torch.no_grad():
                    f0 = teacher.decode(target)
                    fill = ck.lost_creak(wav, f0, vowel=args.gaps_vowel) if args.gaps else None
                    u = torch.rand(wav.shape[0]).tolist()
                    slow = [i for i, v in enumerate(u) if v < args.creak_slow]
                    heard, m = grafter(wav, f0, [i for i, v in enumerate(u) if args.creak_slow <= v < args.creak_slow + args.creak])
                    heard, m_own = grafter(heard, f0, slow, slow="own")
                    weight = 1.0 + 2.0 * m.float()
                    if fill is not None:
                        lost = fill > 0
                        target = torch.where(lost[..., None], pulse_salience(fill, model.cents), target.float())
                        weight = torch.where(lost, weight.clamp_min(3.0), weight)
                        filled += int(lost.sum())
                    if slow:  # creak away from the voice's pitch: its own pulse rate, else what the teacher makes of it
                        target = target.clone()
                        target[slow] = teacher.salience(heard[slow])
                        t = min(target.shape[1], grafter.rate.shape[1])
                        own = grafter.rate[:, :t]
                        if fill is not None:
                            keep = fill[slow] > 0
                            target[slow] = torch.where(keep[..., None], pulse_salience(fill[slow], model.cents), target[slow].float())
                        target[:, :t] = torch.where((own > 0)[..., None], pulse_salience(own, model.cents), target[:, :t].float())
                        weight[:, :t] += 4.0 * (m_own[:, :t] & (own > 0)).float()
                    grafted[0] += int(m.any(1).sum())
                    grafted[1] += int(m.sum())
            pred = model.forward(noisy(heard, args.degrade, args.hum))
            n = pred.shape[1] - k
            # Skip the first frames (no left context yet) and the last ones (teacher sees padding).
            p, y = pred[:, k + 20 : k + n - 8].float(), target[:, 20 : n - 8]
            if weight is None:
                loss = F.binary_cross_entropy_with_logits(p, y)
            else:
                w = weight[:, 20 : n - 8]
                loss = (F.binary_cross_entropy_with_logits(p, y, reduction="none").mean(-1) * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if ema is not None:
                with torch.no_grad():
                    d = min(args.ema, (1 + step) / (10 + step))
                    for a, b in zip(ema.state_dict().values(), model.state_dict().values()):
                        a.lerp_(b, 1 - d) if a.is_floating_point() else a.copy_(b)
            if step % 250 == 0:
                print(f"step {step} loss {loss.item():.5f} {step / (time.time() - t0):.1f} it/s"
                      + (f" | creak on {100 * grafted[0] / (step * args.batch):.0f}% of crops, {grafted[1] / (step * args.batch):.1f} frames each, {filled / (step * args.batch):.1f} own frames filled" if args.creak > 0 else ""), flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                model.eval()
                net = model if ema is None else ema
                fs, ft, fs_hi, ft_hi = [], [], [], []
                with torch.no_grad():
                    for idx_v, path in enumerate(valid):
                        w, sr = sf.read(path, dtype="float32", always_2d=True)
                        wt = torch.from_numpy(w[:, 0]).to(dev)[None]
                        x = torchaudio.functional.resample(wt, sr, 16000)
                        a, b = net(x)[0], teacher(x)[0]
                        m = min(len(a), len(b))
                        fs.append(a[:m]), ft.append(b[:m])
                        if idx_v < 50:  # +10 st high-pitch tracking check (~300-700 Hz)
                            sr_hi = int(round(sr * (2.0 ** (10.0 / 12.0)) / 100.0)) * 100
                            xh = torchaudio.functional.resample(wt, sr_hi, 16000)
                            if xh.shape[-1] > 3200:
                                ah, bh = net(xh)[0], teacher(xh)[0]
                                mh = min(len(ah), len(bh))
                                fs_hi.append(ah[:mh]), ft_hi.append(bh[:mh])
                extra = creak_agreement(net, creak_valid) if args.creak > 0 else {}
                model.train()
                hi_ag = agreement(torch.cat(fs_hi), torch.cat(ft_hi)) if fs_hi else {}
                r = {"step": step, **agreement(torch.cat(fs), torch.cat(ft)), **({f"hi_{k}": v for k, v in hi_ag.items() if k in ("rpa50", "vuv_err")}), **extra}
                log.append(r)
                print("== " + " ".join(f"{a} {b:.4f}" if a != "step" else f"step {b}" for a, b in r.items()), flush=True)
                torch.save({"model": net.state_dict(), "cfg": cfg, "step": step}, out / "pitch.pt")
                (out / "log.json").write_text(json.dumps(log, indent=1))
            if step >= args.steps:
                break


if __name__ == "__main__":
    main()
