"""Block-by-block conversion that computes only what is new.

`causalvc.stream.StreamingVC` re-runs the encoder and pitch tracker over the last
four seconds for every block and regenerates a third of a second of waveform to
emit 20 ms. Every network here only looks backward, so all of that older work is
already final. This runtime keeps, for each layer, the little history the layer
needs (a few frames for a convolution, the attention window for the encoder) and
runs each layer on the new frames alone. Same weights, same output, a fraction
of the work.

Same interface as StreamingVC. Models with decoder lookahead or the diagnostic
conditioning options are not handled here; `streaming()` falls back for those.

With ``graphs``, `prepare()` records one block's work as a CUDA graph and every
later block replays it: a block is a few hundred small kernels, and launching
them one by one from Python costs more than running them. The stream then
starts from the state four seconds of silence leave (instead of from nothing),
which only changes its first three seconds.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import torchaudio

from causalvc.decoder.model import (
    AP_LOOKBACK,
    BREATH_TAPS,
    FRAME,
    HIDDEN_GATE,
    PS_LOOKBACK,
    SR,
    AntiAliasAct,
    CausalLPF,
    Decoder,
    _ap_buffers,
    _ps_idx,
    _tone_buffers,
    aperiodicity,
    gate_hidden,
    pitch_sync_loudness,
    tone,
)
from causalvc.index import lookup
from causalvc.infer import load_encoder
from causalvc.voice import encoder_path, open_part
from causalvc.pitch_causal import load_pitch
from causalvc.stream import (
    DELAY,
    PITCH_EDGE_FRAMES,
    F0_RANGE,
    PITCH_CURVE_LUT_SIZE,
    PITCH_CURVE_UNVOICED,
    REF_TONE,
    _ref_tone,
    apply_pitch_curve,
    build_pitch_curve_lut,
    map_f0,
    normalize_tone,
    smooth_f0,
    update_pitch_meter,
)

TAIL = 4800  # 48 kHz samples of input kept between blocks (100 ms): covers every front end's history

# Rough-moment repair (ADR 0005). Where the input's waveform turns irregular for a moment (vocal fry, creak, a rough
# word edge), the decoder is given the voicing and tone of the last clean frame instead, so the voice does not render
# the roughness. The content stays the frame's own: holding that too blurred ordinary quick consonants into the sound
# before them (phone errors 6.3 -> 8.0 %, UTMOS 3.22 -> 2.85 on one voice; ADR 0010). Uses only audio the stream
# already holds (it runs base_delay frames behind the input): no added delay. CAUSALVC_ROUGH_REPAIR=0 turns it off.
ROUGH_BELOW = 0.6  # periodicity under this is rough (best self-correlation one period on, over 3 periods)
CLEAN_FROM = 0.7  # a voiced frame at or above this, and not next to a rough one, is a clean anchor
REPAIR_BACK = 10  # frames a clean anchor stays usable
REPAIR_GATE_DB = float(os.environ.get("CAUSALVC_ROUGH_REPAIR_GATE_DB", "0"))  # >0: no repair this far under the anchor's loudness
REPAIR_V_LO = 0.22  # raw voicing below this gets zero repair weight (prevents boosting near-unvoiced / bogus-pitch spikes)
REPAIR_V_HI = 0.52  # raw voicing at or above this gets full repair weight (smoothstep ramp in between; zero endpoint kink)
REPAIR_FLAP_DB = 5.0  # nearest-cycle loudness step (dB) marking a fast voiced consonant flap/stop transient (not creak)
REPAIR_FLAP_LOUD_DB = 1.5  # minimum 2-cycle loudness step (dB) confirming a flap so alternating-pulse creak is still repaired
#: A voiced frame whose 3-8 kHz level comes within this many dB of its 100-1000 Hz level is a voiced fricative (z, v,
#: zh, th): its hiss breaks the periodicity, but that is the consonant, not roughness. Such a frame is never rough.
#: CAUSALVC_ROUGH_TREBLE_DB overrides it ("off": repaired like any rough frame).
_env_treble = os.environ.get("CAUSALVC_ROUGH_TREBLE_DB", "-12")
ROUGH_TREBLE_DB = float("inf") if _env_treble.lower() in ("off", "inf") else float(_env_treble)


def _repair_weight(v: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """Smoothstep voicing-confidence weight in [0, 1] for rough-moment repair: 0 below REPAIR_V_LO, 1 from REPAIR_V_HI."""
    vf = v.float()
    if REPAIR_V_HI > REPAIR_V_LO:
        u = ((vf - REPAIR_V_LO) / (REPAIR_V_HI - REPAIR_V_LO)).clamp(0.0, 1.0)
        w = u * u * (3.0 - 2.0 * u)
    elif REPAIR_V_LO > 0.0:
        w = (vf >= REPAIR_V_LO).float()
    else:
        w = torch.ones_like(vf)
    return torch.where(ok, w, torch.zeros_like(w))
_P_LAGS = 21  # lags 0.95..1.05 periods
_P_SPAN = 3072  # 48 kHz samples compared per lag: 3 periods at 50 Hz = 2880 (+ margin)
_p_cache: dict = {}


def _p_buffers(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """periodicity_frames' sample offsets and lag fractions on this device (cached before CUDA graph capture)."""
    key = str(device)
    if key not in _p_cache:
        _p_cache[key] = (
            torch.arange(_P_SPAN, device=device, dtype=torch.float32),
            torch.linspace(0.95, 1.05, _P_LAGS, device=device, dtype=torch.float32),
        )
    return _p_cache[key]

# Octave guard (ADR 0005). The pitch tracker picks its strongest pitch frame by frame; for a moment of period doubling
# the half-pitch can come out on top while the voice's own pitch is still strongly there, and the output would drop an
# octave. On a sudden drop, the tracker stays on a pitch near the last one when that is still strongly present in the
# tracker's salience, OR when a ~1-octave drop shows clear period-doubling in the input spectrum (odd multiples 1f and
# 3f depressed below the even multiples 2f and 4f — catching subharmonic creak even when the tracker suppresses salience
# at 2f). CAUSALVC_OCTAVE_GUARD=0 turns it off.
GUARD_DROP_ST = 7.5  # a one-frame fall larger than this (semitones) is checked (salience path)
GUARD_BINS = 15  # +-3 semitones (20-cent bins) around the last pitch
GUARD_SHARE = 0.35  # stay there when its salience is at least this share of the frame's strongest
GUARD_MAX = int(os.environ.get("CAUSALVC_OCTAVE_GUARD_MAX", "30"))  # consecutive guarded frames before it lets go
GUARD_OCT_MIN_ST = 9.5  # spectral subharmonic check only applies to ~1-octave drops (9.5..14.5 st)
GUARD_OCT_MAX_ST = 14.5
GUARD_SUB1_DB = -8.0  # H1 must be at least this far below H2 (dB)
GUARD_SUB3_DB = -4.0  # H3 must be at least this far below avg(H2, H4) (dB; avoids HPF / narrow-F1 false locks)
_OG_NWIN = 960  # 60 ms at 16 kHz (fits inside the 1120 + 160*m window with no padding for base_delay <= 4)
_OG_NFFT = 2048  # 7.8125 Hz bin spacing
_OG_DF = 16000.0 / _OG_NFFT
_og_cache: dict = {}


def _og_buffers(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Octave-guard spectral window, sample offsets, and harmonic bin offsets on this device (cached before capture)."""
    key = str(device)
    if key not in _og_cache:
        _og_cache[key] = (
            torch.hann_window(_OG_NWIN, periodic=True, device=device),
            torch.arange(_OG_NWIN, device=device),
            torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], device=device),
        )
    return _og_cache[key]


def _subharm_spectra(wav16: torch.Tensor, m: int, base_delay: int) -> torch.Tensor:
    """Power spectrum [m, _OG_NFFT // 2 + 1] centred on each of the m output frames in wav16."""
    win, s_off, _ = _og_buffers(wav16.device)
    pad = _OG_NWIN // 2
    lead_frames = wav16.shape[0] // 160 - m
    # Frame t is centred on sample 160 * (lead_frames - base_delay + t). When base_delay == 1 (10 ms causal pitch),
    # clamping keeps the 60 ms window inside real audio instead of right-padding 10 ms of zeros; for 2 <= base_delay <= 4
    # the window is centred identically with zero padding.
    starts = ((lead_frames - base_delay) + torch.arange(m, device=wav16.device)) * 160 - pad
    if wav16.shape[0] >= _OG_NWIN:
        starts = starts.clamp(0, wav16.shape[0] - _OG_NWIN)
        frames = wav16.float()[starts[:, None] + s_off[None]] * win
    else:
        wp = F.pad(wav16.float(), (pad, pad))
        starts = (starts + pad).clamp(0, wp.shape[0] - _OG_NWIN)
        frames = wp[starts[:, None] + s_off[None]] * win
    return torch.fft.rfft(frames, n=_OG_NFFT, dim=-1).abs().pow(2)


def _is_subharmonic_frames(spec: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
    """spec [m, F], f0 [m] (Hz) -> bool [m]: True when odd multiples 1f and 3f are depressed below even 2f and 4f,
    indicating mild period-doubling where the true fundamental is 2*f0 rather than a real note at f0."""
    _, _, bin_offs = _og_buffers(spec.device)
    f_bins = spec.shape[1]
    f0f = f0.float().clamp_min(1.0)
    hs = []
    for k in range(1, 5):
        c = (k * f0f / _OG_DF).round()
        bins = (c[:, None] + bin_offs[None]).clamp(0, f_bins - 1)
        freq_err = (bins * _OG_DF - k * f0f[:, None]).abs()
        ok = freq_err <= torch.maximum(0.30 * f0f[:, None], torch.full_like(f0f[:, None], _OG_DF * 1.01))
        vals = torch.where(ok, spec.gather(1, bins.long()), torch.zeros_like(bins))
        hs.append(vals.max(dim=1).values)
    H_db = 10.0 * torch.log10(torch.stack(hs, dim=1) + 1e-12)  # [m, 4]: H1..H4
    d1 = H_db[:, 0] - H_db[:, 1]
    d3 = H_db[:, 2] - 0.5 * (H_db[:, 1] + H_db[:, 3])
    in_band = (f0f >= 50.0) & (4.0 * f0f < 7800.0)
    return in_band & (d1 < GUARD_SUB1_DB) & (d3 < GUARD_SUB3_DB)

# Creak repair. In vocal fry the tracker's guesses spread over many pitches, so no single one is strong: the frame reads as
# barely voiced, or not at all, and the voice breaks up. Two rules, both only where the sound is dark (creak is, hiss and
# breath are not): confidence also counts the SUM of the guesses, and a gap in the pitch is bridged for up to CREAK_FRAMES
# with the pitch from just before it. FastStreamingVC.set_creak_repair switches them while the stream runs.
# The level is left to the denoiser even where it cuts into creak: holding it up let fans and hum through after words.
CREAK_SUM = (0.10, 0.35)  # salience summed over the bins, as a share of a clean voice's (CREAK_SUM_FULL): none .. full
CREAK_SUM_FULL = 3.17
CREAK_DARK_DB = (6.0, 12.0)  # 100-1000 Hz over 3-8 kHz (dB): the sum counts for nothing at the first, fully from the second
CREAK_FRAMES = 10  # longest gap bridged (10 ms frames)
CREAK_BRIDGE_DARK_DB = 10.0  # a bridged frame is at least this dark ...
CREAK_BRIDGE_DROP_DB = 26.0  # ... and no further than this under the speech's recent loudest (which fades 3 dB a second)
CREAK_SURE = 0.3  # voicing above this: the tracker's own pitch stands, and is the one remembered
CREAK_VOICING = 0.85  # voicing of a bridged frame, fading over its last frames
CREAK_FLOOR_DB = 6.0  # a bridged frame is at least this far above the room's steady noise ...
CREAK_FLOOR_RISE_DB = 0.3  # ... whose level is the lowest heard, rising by this per frame without a sure pitch
CREAK_SILENT_DB = -60.0  # below this (about -116 dBFS) the input is zeros, muted or not started: that isn't the room
CREAK_SHUT_DB = 14.0  # a fall this far under a peak that fades by CREAK_SHUT_FADE_DB a frame: a p, t or k closing, not creak
CREAK_SHUT_FADE_DB = 0.6
CREAK_QUIET = 3  # frames of quiet or hiss in a row that end a word: one between two slow pulses doesn't


def _creak_levels(spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """_subharm_spectra [m, F] -> (darkness, level) in dB, each [m]."""
    low, high = spec[:, 13:128].sum(1), spec[:, 384:1024].sum(1)
    return 10.0 * torch.log10((low + 1e-9) / (high + 1e-9)), 10.0 * torch.log10(spec.sum(1) + 1e-9)


# "s" filter (ADR 0009). The tighter 6 -> 24 kHz filter the app gives v4.5 voices (decoder.filters) stops a high voice's
# lowest harmonics mirroring into 5.2-6 kHz, but it also takes the "s" there, and no single filter keeps one and stops
# the other. Mirrored lines come from voiced harmonics, so where the excitation is unvoiced and the input is hissy, the
# voice's own (trained) filter is faded in instead. Opens over a frame, closes over half of one, and closes a frame
# early when voicing comes next (the excitation glides into it). CAUSALVC_S_FILTER=0 turns it off.
S_TREBLE_DB = (0.0, 10.0)  # treble_ratio_frames: closed at or below the first, fully open from the second
S_VOICING = 0.3  # excitation voicing at or above this: closed (unvoiced: fully open)
S_FLOOR_DB = (-60.0, -50.0)  # input level (dBFS, 30 ms): closed at or below the first, no limit from the second (room hiss)


def filter_alignment(tight: torch.Tensor, wide: torch.Tensor, rate: float, top: float = 4500.0) -> int:
    """Samples to delay the `wide` minimum-phase filter so a mix with `tight` neither notches nor combs below `top`
    Hz: the delay whose 50/50 mix loses least, worst case over 500 Hz .. top. Filters in CausalLPF's weight order."""
    n = 8192
    ht = torch.fft.rfft(tight.flatten().flip(0).double(), n)
    hw = torch.fft.rfft(wide.flatten().flip(0).double(), n)
    f = torch.fft.rfftfreq(n, 1.0 / rate, dtype=torch.float64)
    band = (f >= 500.0) & (f <= top)
    best, best_loss = 0, float("inf")
    for d in range(0, max(tight.shape[-1], wide.shape[-1])):
        hd = hw * torch.exp(-2j * torch.pi * f * d / rate)
        mix = (0.5 * (hd + ht)).abs() / (0.5 * (hd.abs() + ht.abs()) + 1e-12)
        loss = float(-mix[band].min().log())  # the worst bin
        if loss < best_loss:
            best, best_loss = d, loss
    return best


def periodicity_frames(
    buf: torch.Tensor,
    centres: torch.Tensor,
    f0: torch.Tensor,
    end_limit: torch.Tensor | None = None,
    shift_start: torch.Tensor | None = None,
) -> torch.Tensor:
    """Best normalised correlation of a 3-period window around each centre (samples in buf, 48 kHz) with itself one
    period on (lags 0.95..1.05 periods), as the offline periodicity measure does; fixed shapes, so a
    recorded graph can run it. -1 where unvoiced or there is not one period to compare."""
    n = buf.shape[0]
    P = SR / f0.float().clamp_min(50.0)
    h = (1.5 * P).floor()
    lim = torch.full_like(P, float(n)) if end_limit is None else (torch.ones_like(P) * end_limit)
    end = torch.minimum(centres + h + (1.05 * P).floor() + 2.0, lim)
    # In parallel-clean mode (shift_start == 1), shift start earlier when end hits the shorter clean lookahead
    # boundary so 3 full periods still fit down to 50 Hz; with denoiser off (shift_start == 0 / None), bit-identical.
    base_start = centres - h
    if shift_start is not None:
        span = 2.0 * h + (1.05 * P).floor() + 2.0
        start = torch.lerp(base_start, torch.minimum(base_start, end - span), shift_start).clamp_min(0.0)
    else:
        start = base_start.clamp_min(0.0)
    idx, lags_frac = _p_buffers(buf.device)
    L = (P[:, None] * lags_frac[None, :]).round()  # [M, _P_LAGS]
    nlen = (end - start)[:, None] - L  # [M, _P_LAGS]
    pos = start[:, None, None] + idx[None, None, :]  # [M, 1, _P_SPAN]
    mask = (idx[None, None, :] < nlen[:, :, None]).float()  # [M, _P_LAGS, _P_SPAN]
    if end_limit is None:
        u_idx = pos.clamp(0, n - 1).long()
        w_idx = (pos + L[:, :, None]).clamp(0, n - 1).long()
    else:
        hi = end_limit.long() - 1
        u_idx = torch.minimum(pos.clamp_min(0.0).long(), hi)
        w_idx = torch.minimum((pos + L[:, :, None]).clamp_min(0.0).long(), hi)
    u = buf[u_idx] * mask
    w = buf[w_idx] * mask
    cnt = mask.sum(-1, keepdim=True).clamp_min(1.0)
    u = (u - u.sum(-1, keepdim=True) / cnt) * mask
    w = (w - w.sum(-1, keepdim=True) / cnt) * mask
    r = (u * w).sum(-1) / ((u * u).sum(-1) * (w * w).sum(-1) + 1e-12).sqrt()
    r = torch.where(nlen >= P[:, None], r, torch.full_like(r, -1.0))
    return torch.where(f0 > 0, r.max(dim=-1).values, torch.full_like(P, -1.0))


_TR_N = 1440  # 30 ms at 48 kHz: 33.3 Hz bins
_TR_LO, _TR_HI = slice(3, 31), slice(90, 241)  # 100-1000 Hz, 3-8 kHz
_tr_cache: dict = {}


def _tr_buffers(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """treble_ratio_frames' window and sample offsets on this device (made before a graph records, like _ps_idx)."""
    key = str(device)
    if key not in _tr_cache:
        _tr_cache[key] = (torch.hann_window(_TR_N, periodic=True, device=device), torch.arange(_TR_N, device=device) - _TR_N // 2)
    return _tr_cache[key]


def treble_ratio_frames(
    buf: torch.Tensor,
    centres: torch.Tensor,
    end_limit: torch.Tensor | None = None,
) -> torch.Tensor:
    """dB of 3-8 kHz over 100-1000 Hz energy in a 30 ms Hann window around each centre (samples in buf, 48 kHz):
    voiced fricatives sit near or above 0 dB, vowels and fry some 20-40 dB below. Fixed shapes (recorded graphs)."""
    win, off = _tr_buffers(buf.device)
    raw_idx = centres.long()[:, None] + off[None]
    idx = raw_idx.clamp(0, buf.shape[0] - 1) if end_limit is None else torch.minimum(raw_idx.clamp_min(0), end_limit.long() - 1)
    p = torch.fft.rfft(buf[idx].float() * win, dim=1).abs().pow(2)
    return 10.0 * (torch.log10(p[:, _TR_HI].sum(1) + 1e-12) - torch.log10(p[:, _TR_LO].sum(1) + 1e-12))


def check_tail_capacity(base_delay: int) -> None:
    """Ensure pitch_sync_loudness, aperiodicity, and tone slices stay non-negative inside the 100 ms TAIL buffer."""
    assert (
        base_delay * FRAME + PS_LOOKBACK <= TAIL
        and base_delay * FRAME + AP_LOOKBACK <= TAIL
        and (base_delay + 1) * FRAME <= TAIL
    ), f"base_delay={base_delay} exceeds TAIL={TAIL // FRAME} frames"


def supported(dec: Decoder) -> bool:
    return dec.lookahead == 0 and set(dec.smooth_in) <= {"c", "p", "h", "g"} and dec.mel is None and dec.exc in ("full", "bandlimit", "multirate")


def map_f0_tensor(f0: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """`map_f0` with its settings in a tensor, p = [ratio, offset, ceiling, keep, floor, floor_keep, bounded],
    so a recorded graph follows changes to them. bounded is 1 when offset, ceiling, or floor is in use."""
    y = (f0 * p[0] + p[1]).clamp(*F0_RANGE)
    c = p[2]
    fl = torch.where(c > 0, torch.minimum(p[4], c), p[4])
    y = torch.where((fl > 0) & (y < fl), fl * (y / fl.clamp_min(1e-6)) ** p[5], y)
    y = torch.where((c > 0) & (y > c), c * (y / c.clamp_min(1e-6)) ** p[3], y)
    y = y.clamp(*F0_RANGE)
    return torch.where(p[6] > 0, torch.where(f0 > 0, y, torch.zeros_like(f0)), f0 * p[0])


class FastStreamingVC:
    def __init__(self, decoder: str | dict, pitch: str, device: str = "cuda:0", encoder: str | None = None, level: float | None = None,
                 graphs: bool = False):
        assert level is None, "the automatic input gain lives in StreamingVC only"
        ckpt = decoder if isinstance(decoder, dict) else torch.load(open_part(decoder), map_location="cpu", weights_only=True)
        self.device, self.speakers = device, ckpt["speakers"]
        enc_src = encoder_path(encoder or ckpt.get("encoder"))
        self.enc = load_encoder(enc_src, device)
        self.pitch = load_pitch(pitch, device)
        self.dec = Decoder(len(self.speakers), **ckpt["cfg"])
        self.dec.load_state_dict(ckpt["generator"])
        self.dec.to(device).eval().requires_grad_(False)
        assert supported(self.dec), "this decoder needs causalvc.stream.StreamingVC"
        # Weight normalisation recomputes every kernel on every call; the weights are fixed now, so store them plain.
        for mod in self.dec.modules():
            if torch.nn.utils.parametrize.is_parametrized(mod, "weight"):
                torch.nn.utils.parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)
        # Rotary position factors for every length the attention cache can have, computed once.
        e = self.enc
        d = e.blocks[0].qkv.out_features // 3 // e.blocks[0].heads // 2
        freq = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(d, device=device) / d)
        ang = torch.arange(e.window + 64, device=device)[:, None].float() * freq[None]
        self.rot = (ang.cos(), ang.sin())
        # The same filter as torchaudio.functional.resample, built once (and so recordable in a graph).
        self.resample = torchaudio.transforms.Resample(SR, 16000).to(device)
        self.hop100 = getattr(self.enc, "hop", 320) == 160
        self.base_delay = max(self.enc.lookahead, self.pitch.lookahead + PITCH_EDGE_FRAMES) if self.hop100 else DELAY
        glide_next = self.dec.source.glide == "next"
        want_ahead = os.environ.get("CAUSALVC_PITCH_AHEAD", "1") not in ("0", "off", "false")
        # With glide="next", Source needs f0[t+1] to glide across frame t. When the pitch tracker can run 1 frame
        # ahead of base_delay (pitch_delay = base_delay - 1 >= pitch.lookahead + 1), f0[t+1] is already known
        # when content[t] finishes, eliminating the 10 ms pending_h / late stall (40 ms -> 30 ms).
        self.pitch_ahead = int(glide_next and want_ahead and (self.base_delay - 1 >= self.pitch.lookahead + 1))
        self.pitch_delay = self.base_delay - self.pitch_ahead
        self.late = int(glide_next and not self.pitch_ahead)
        # Parallel lookahead-absorbed clean path (e.g. RNNoise, 2 frames = 20 ms): active when D_clean = base_delay - 2 >= 1
        # so causal features + next-frame aperiodicity/rough-repair/s_open stay inside clean audio with 0 ms added latency.
        self.clean_shift = 2 if self.base_delay >= 3 else 0
        self.parallel_clean = torch.zeros((), device=device)
        # Front-end signatures so copy_frontend_state never pastes caches across incompatible encoders/trackers.
        self._enc_sig = (
            os.path.abspath(str(enc_src)) if enc_src is not None else None,
            self.enc.lookahead,
            getattr(self.enc, "hop", 320),
            self.enc.window,
        )
        self._pitch_sig = (
            os.path.abspath(str(pitch)) if pitch is not None else None,
            self.pitch.lookahead,
            self.pitch_delay,
        )
        self._pitch_lead = 1120
        self.rough_repair = os.environ.get("CAUSALVC_ROUGH_REPAIR", "1") not in ("0", "off", "false")
        self.octave_guard = os.environ.get("CAUSALVC_OCTAVE_GUARD", "1") not in ("0", "off", "false")
        self.s_filter = os.environ.get("CAUSALVC_S_FILTER", "1") not in ("0", "off", "false")
        self.delay = self.base_delay + self.late
        if self.hop100:
            assert self.enc.lookahead <= self.base_delay
        else:
            assert self.enc.lookahead * 2 <= DELAY - 1 and self.pitch.lookahead + 4 <= DELAY + 1
        check_tail_capacity(self.base_delay)
        self.ratio, self.offset, self.ceiling, self.keep, self.floor, self.floor_keep = 1.0, 0.0, 0.0, 1.0, 0.0, 1.0
        # Kept in place (a recorded graph reads them where they are): the speaker and the pitch settings.
        self.spk = torch.zeros(1, dtype=torch.long, device=device)
        self.pmap = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0], device=device)
        self.pitch_lut = torch.zeros(PITCH_CURVE_LUT_SIZE, device=device)
        self.curve_pivot = torch.tensor(120.0, device=device)
        self.curve_enabled = torch.zeros((), device=device)
        self.meter_f0 = torch.zeros(3, device=device)
        # The voice's index (causalvc.index), if it has one, and how strongly it is blended in (0-1).
        self.index = self.index_unit = self.index_mask = None
        self._index_active = True
        self.index_rate, self.rate = torch.zeros((), device=device), 0.0
        # Gated hidden-frame smoothing (decoder.model.gate_hidden): its strength, read by a recorded graph, so the
        # app can switch it on any voice while the stream runs (0 = off, exactly as without it). Voices trained
        # with it (smooth_in "g") start with it on.
        self.hidden_gate = torch.full((), HIDDEN_GATE if "g" in self.dec.smooth_in else 0.0, device=device)
        # Creak repair (set_creak_repair), read by a recorded graph: 0 = off, exactly as without it.
        self.creak_repair = torch.zeros((), device=device)
        # How far back (encoder frames) the content encoder's attention looks, read by a recorded graph: the cache stays
        # at the trained window and older keys are masked, so the app can shorten it while the stream runs. Shorter
        # keeps long held notes from drifting (the encoder learned from speech, whose vowels are short).
        self.look_back = torch.full((), float(self.enc.window), device=device)
        _ps_idx(torch.device(device))
        _tr_buffers(self.look_back.device)
        _p_buffers(self.look_back.device)
        _og_buffers(self.look_back.device)
        if self.dec.source.aper:
            _ap_buffers(torch.device(device))
        self.tone_ref = torch.tensor(ckpt.get("tone_ref") or REF_TONE, dtype=torch.float32, device=device)  # what the tone lift aims for
        if self.dec.tone is not None:
            _tone_buffers(torch.device(device))
            _ref_tone(torch.device(device))
        self.graphs = bool(graphs) and str(device).startswith("cuda")
        self.graph = None
        self.graph_multistream = False
        self.reset()

    def set_voice(
        self,
        speaker: str,
        semitones: float = 0.0,
        offset_hz: float = 0.0,
        ceiling_hz: float = 0.0,
        ceiling_keep: float = 1.0,
        floor_hz: float = 0.0,
        floor_keep: float = 1.0,
    ) -> None:
        """The voice to convert to and its pitch mapping; see ``map_f0``."""
        self.spk.fill_(self.speakers.index(speaker))
        self.ratio, self.offset = 2.0 ** (semitones / 12.0), float(offset_hz)
        self.ceiling, self.keep = float(ceiling_hz), float(ceiling_keep)
        self.floor, self.floor_keep = float(floor_hz), float(floor_keep)
        bounded = float(self.offset != 0.0 or self.ceiling > 0.0 or self.floor > 0.0)
        vals = torch.tensor(
            [
                self.ratio,
                self.offset,
                self.ceiling,
                max(0.0, min(1.0, self.keep)),
                self.floor,
                max(0.0, min(1.0, self.floor_keep)),
                bounded,
            ],
            device=self.pmap.device,
            dtype=self.pmap.dtype,
        )
        self.pmap.copy_(vals)

    def set_pitch_curve(
        self,
        mode: str = "off",
        strength: float = 0.35,
        pivot_hz: float = 120.0,
        points=None,
    ) -> None:
        """Update the contour-split pitch curve LUT and baseline pivot in place (CUDA-graph safe)."""
        lut = build_pitch_curve_lut(mode, strength, points)
        self.pitch_lut.copy_(torch.tensor(lut, device=self.device, dtype=self.pitch_lut.dtype))
        self.curve_pivot.fill_(max(F0_RANGE[0], min(F0_RANGE[1], float(pivot_hz))))
        active = 1.0 if (mode in ("m2f", "f2m") and float(strength) > 0.0) or mode == "custom" else 0.0
        self.curve_enabled.fill_(active)

    def latest_pitch_hz(self) -> tuple[float, float]:
        """Most recent block's mean voiced (input_hz, output_hz); held up to 150 ms after the last voiced frame."""
        vals = self.meter_f0.detach().cpu().tolist()
        return float(vals[0]), float(vals[1])

    def set_index(
        self,
        frames: torch.Tensor | None,
        mask: torch.Tensor | None = None,
        active: bool = True,
    ) -> None:
        """The voice's index frames [N, C] (None: no index). Set before ``prepare``: a recorded graph
        either looks up in the index or does not."""
        self.graph = None
        self._index_active = bool(active) if frames is not None else False
        if frames is None:
            self.index = self.index_unit = self.index_mask = None
            self.index_rate.fill_(0.0)
        else:
            self.index = frames.to(self.device, torch.float32)
            self.index_unit = torch.nn.functional.normalize(self.index, dim=-1)
            self.index_mask = None if mask is None else mask.to(self.device, torch.float32)
            self.index_rate.fill_(self.rate if self._index_active else 0.0)

    def update_index_in_place(
        self,
        frames: torch.Tensor | None,
        frames_unit: torch.Tensor | None,
        active_len: int,
        active: bool = True,
    ) -> None:
        """Update an existing fixed-shape index in place (CUDA-graph safe, for live merge preview)."""
        if self.index is None:
            return
        if not active or active_len <= 0 or frames is None or frames_unit is None:
            self._index_active = False
            self.index_rate.fill_(0.0)
            return
        with torch.no_grad():
            self.index[:active_len].copy_(frames)
            self.index_unit[:active_len].copy_(frames_unit)
            if self.index_mask is not None:
                self.index_mask[:active_len].fill_(0.0)
                if active_len < self.index_mask.shape[0]:
                    self.index_mask[active_len:].fill_(-1e4)
        self._index_active = True
        self.index_rate.fill_(self.rate)

    def set_index_rate(self, rate: float) -> None:
        """How much of each content frame comes from the index (0 = none, 1 = all)."""
        self.rate = max(0.0, min(1.0, float(rate)))
        self.index_rate.fill_(self.rate if self._index_active else 0.0)

    def set_hidden_gate(self, on: bool) -> None:
        """Switch gated hidden-frame smoothing (steadier held vowels) on or off; the stream carries on."""
        self.hidden_gate.fill_(HIDDEN_GATE if on else 0.0)

    def set_creak_repair(self, on: bool) -> None:
        """Switch creak repair (the voice carries on through vocal fry) on or off; the stream carries on."""
        self.creak_repair.fill_(1.0 if on else 0.0)

    def set_look_back(self, seconds: float) -> None:
        """Limit the content encoder's attention to the last `seconds` (at most what it was trained with, which is
        also what 0 or anything longer gives); the stream carries on."""
        frames = round(float(seconds) * 16000 / getattr(self.enc, "hop", 320)) if seconds > 0 else self.enc.window
        self.look_back.fill_(float(max(1, min(self.enc.window, frames))))

    @torch.inference_mode()  # the recorded state tensors were made in inference mode
    def reset(self) -> None:
        if self.graph is not None:  # back to the recorded starting state, in place
            for buf, start in zip(self.static, self.snapshot):
                buf.copy_(start)
            self.meter_f0.zero_()
            self.frames = self.snapshot_frames
            return
        d = self.device
        self.tail = torch.zeros(TAIL, device=d)  # newest input, 48 kHz
        self.clean_tail = torch.zeros(TAIL, device=d)  # newest parallel-denoised input, 48 kHz (delayed clean_shift frames)
        self.gate_tail = torch.ones(TAIL // FRAME, device=d)  # per-frame noise-gate gain aligned with clean_tail
        self.gate_last = torch.ones(1, device=d)  # previous output frame's gate gain for click-free ramping
        self.st: dict = {}  # per-layer history, created on first use
        self.steps: list[torch.Tensor] = []  # newest encoder outputs [768]; the last is the newest step
        self.phase = torch.zeros(1, dtype=torch.float64, device=d)
        self.prev_f0 = torch.zeros(1, device=d)
        self.smooth_state = torch.zeros(1, device=d)
        self.curve_state = torch.full((1,), PITCH_CURVE_UNVOICED, device=d)
        self.tone_state = torch.cat([self.tone_ref, self.tone_ref.new_zeros(1)])
        self.meter_f0.zero_()
        self.pending_raw_f0 = torch.zeros(1, device=d)
        self.pending_f0 = torch.zeros(1, device=d)
        self.pending_v = torch.zeros(1, device=d)
        self.pending_h = None  # features of the newest frame, waiting for its excitation (glide="next")
        if self.dec.source.aper:
            self.prev_ap = torch.ones(1, self.dec.source.aper, device=d)
            self.pending_ap = torch.ones(1, self.dec.source.aper, device=d)
            self.breath_white = torch.zeros(1, self.dec.source.aper, BREATH_TAPS - 1, device=d)
        else:
            self.prev_ap = self.pending_ap = self.breath_white = None
        self.s_align: dict = {}  # "s" filter: delay of the trained filter against the tighter one, per pair
        self.rp = None  # rough-moment repair: anchor (tone, voicing, loudness), age, state flag (0/1/2), prev loud_fast, prev loud
        self.og = None  # octave guard: the last frame's pitch and salience bin (0 unvoiced); guarded frames in a row
        # Creak repair: the last sure pitch (Hz, 0 none), frames since it, the speech's recent loudest (dB), quiet frames in a
        # row, the room's steady noise (dB), the fading peak (dB).
        self.cr = None
        self.frames = 0  # 100 Hz frames of input received so far

    # ---- history helpers -------------------------------------------------

    def _hist(self, key, x: torch.Tensor, n: int) -> torch.Tensor:
        """x [..., T] preceded by the last n samples seen under this key (zeros at the start); remembers the new tail."""
        old = self.st.get(key)
        if old is None:
            old = x.new_zeros(*x.shape[:-1], n)
        z = torch.cat([old, x], dim=-1)
        self.st[key] = z[..., z.shape[-1] - n :]
        return z

    def _cconv(self, m, x: torch.Tensor, key) -> torch.Tensor:
        """A causal convolution (decoder.model.CConv) on new frames only."""
        return m.conv(self._hist(key, x, m.pad)) if m.pad else m.conv(x)

    def _lpf(self, lpf: CausalLPF, x: torch.Tensor, key) -> torch.Tensor:
        return F.conv1d(self._hist(key, x, lpf.pad), lpf.weight, groups=lpf.channels)

    def _s_delay(self, tight: CausalLPF, wide: CausalLPF, rate: int) -> int:
        """filter_alignment for this pair, worked out once (the filters are fixed until set_ups_filter)."""
        key = (id(tight), id(wide))
        if key not in self.s_align:
            self.s_align[key] = filter_alignment(tight.weight[0].float().cpu(), wide.weight[0].float().cpu(), rate)
        return self.s_align[key]

    def _s_ramp(self, s_open: torch.Tensor, n: int, key="s.last") -> torch.Tensor:
        """Per-frame openness [m] -> per-sample weight [m * n]: from the last frame's value, opening over the
        frame and closing over its first half."""
        last = self.st.get(key)
        if last is None:
            last = s_open.new_zeros(1)
        before = torch.cat([last, s_open[:-1]])
        t = torch.arange(1, n + 1, device=s_open.device, dtype=s_open.dtype) / n
        step = torch.where((s_open > before)[:, None], t[None], (2 * t).clamp(max=1.0)[None])
        self.st[key] = s_open[-1:]
        return (before[:, None] + (s_open - before)[:, None] * step).flatten()

    def _s_open(
        self,
        buf: torch.Tensor,
        raw_f0: torch.Tensor,
        v: torch.Tensor,
        m: int,
        D: int,
        use_v: bool,
        next_f0: torch.Tensor | None = None,
        next_v: torch.Tensor | None = None,
        end_limit: torch.Tensor | None = None,
    ):
        """Per frame of this block, how far the trained filter may open (see S_TREBLE_DB); with glide="next" closed
        early where the next frame is voiced (using next_f0/next_v when pitch runs ahead, or a 1-frame pending hold
        when late=1)."""
        have_next = next_f0 is not None
        cnt = m + 1 if have_next else m
        rf = torch.cat([raw_f0, next_f0]) if have_next else raw_f0
        vv = torch.cat([v, next_v]) if (have_next and next_v is not None) else v
        k = torch.arange(cnt, device=buf.device, dtype=torch.float32)
        centres = buf.shape[0] - (D + m - k) * FRAME + FRAME // 2
        tr = treble_ratio_frames(buf, centres, end_limit=end_limit)
        lo, hi = S_TREBLE_DB
        voicing = (vv.clamp(0.0, 1.0) if use_v else torch.ones_like(rf)) * (rf > 0).float()
        o = ((tr - lo) / (hi - lo)).clamp(0.0, 1.0) * (1.0 - voicing / S_VOICING).clamp(0.0, 1.0)
        _, off = _tr_buffers(buf.device)
        raw_idx = centres.long()[:, None] + off[None]
        l_idx = raw_idx.clamp(0, buf.shape[0] - 1) if end_limit is None else torch.minimum(raw_idx.clamp_min(0), end_limit.long() - 1)
        level = 10.0 * torch.log10(buf[l_idx].pow(2).mean(1) + 1e-12)
        o = o * ((level - S_FLOOR_DB[0]) / (S_FLOOR_DB[1] - S_FLOOR_DB[0])).clamp(0.0, 1.0)
        if have_next:
            return torch.minimum(o[:-1], o[1:])
        if not self.late:
            return o
        pending = self.st.get("s.pending")
        if pending is None:
            pending = o.new_zeros(1)
        self.st["s.pending"] = o[-1:]
        return torch.minimum(torch.cat([pending, o[:-1]]), o)

    def _aa_act(self, act: AntiAliasAct, x: torch.Tensor, key) -> torch.Tensor:
        b, c, t = x.shape
        u = F.conv1d(self._hist((key, "u"), x, act.pad_up), act.w_up.to(x.dtype), groups=c).view(b, c, 2, t).transpose(2, 3).reshape(b, c, 2 * t)
        u = act.act(u) if act.act is not None else F.leaky_relu(u, 0.1)
        return F.conv1d(self._hist((key, "d"), u, act.pad_dn), act.w_dn.to(u.dtype), stride=2, groups=c)

    # ---- content encoder -------------------------------------------------

    def _encode(self, wav16: torch.Tensor, n: int) -> torch.Tensor:
        """The last 240 + hop * n samples at 16 kHz -> n new encoder steps [n, 768]."""
        e = self.enc
        m = torch.log(e.mel(wav16[None]).clamp_min(1e-5))  # [1, mels, 2n at 50 Hz or n at 100 Hz]
        h = F.gelu(e.conv1(self._hist("e.mel", m, 2)))
        h2_pad = 3 if getattr(e, "hop", 320) == 160 else 2
        x = F.gelu(e.conv2(self._hist("e.h", h, h2_pad))).transpose(1, 2)  # [1, n, dim]
        b, t, c = x.shape
        cached = self.st["e.k", 0].shape[2] if ("e.k", 0) in self.st else 0
        total = cached + t
        # The cache holds the trained window; `look_back` (a tensor, so a recorded graph follows it) may mask the oldest.
        pos = torch.arange(total, device=x.device)
        rel = pos[-t:, None] - pos[None, :]
        mask = (rel >= 0) & (rel <= self.look_back)
        for i, blk in enumerate(e.blocks):
            q, k, v = blk.qkv(blk.n1(x)).view(b, t, 3, blk.heads, c // blk.heads).permute(2, 0, 3, 1, 4)
            if ("e.k", i) in self.st:
                k, v = torch.cat([self.st["e.k", i], k], dim=2), torch.cat([self.st["e.v", i], v], dim=2)
            # keep what the next step may attend to: itself plus `window` frames back means `window` cached frames
            self.st["e.k", i], self.st["e.v", i] = k[:, :, -e.window :], v[:, :, -e.window :]
            a = F.scaled_dot_product_attention(self._rot(q, total - t, total), self._rot(k, 0, total), v, attn_mask=mask)
            x = x + blk.proj(a.transpose(1, 2).reshape(b, t, c))
            hh = self._hist(("e.c", i), blk.n2(x).transpose(1, 2), blk.kernel - 1)
            x = x + blk.conv_out(F.gelu(blk.conv(hh).transpose(1, 2)))
            x = x + blk.ff(blk.n3(x))
        return e.head(e.norm(x))[0]

    def _rot(self, x: torch.Tensor, a: int, b: int) -> torch.Tensor:
        """encoder.model.rotary for positions a..b-1, from the stored factors."""
        cos, sin = self.rot[0][a:b], self.rot[1][a:b]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    # ---- pitch tracker ---------------------------------------------------

    def _pitch_with_voicing(self, wav16: torch.Tensor, m: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The last `_pitch_lead + 160 m` samples at 16 kHz -> (F0 [m], voicing [m]) of m new frames."""
        p = self.pitch
        # The m newest frames pitch_delay allows (base_delay - 1 when pitch runs ahead for glide="next").
        lead_frames = wav16.shape[0] // 160 - m
        off = lead_frames - self.pitch_delay + self.pitch.lookahead
        mel = torch.log(p.mel(wav16[None]).clamp_min(1e-5))[..., off : off + m]
        x = p.inp(self._hist("p.mel", mel, 2))
        for i, b in enumerate(p.blocks):
            y = b.dw(self._hist(("p.b", i), x, b.pad)).transpose(1, 2)
            x = x + b.fc2(F.gelu(b.fc1(b.norm(y)))).transpose(1, 2)
        x = x.transpose(1, 2)
        g, self.st["p.gru"] = p.gru(x, self.st.get("p.gru"))
        sal = torch.sigmoid(p.head(torch.cat([x, g], dim=-1)))
        spec = _subharm_spectra(wav16, m, self.pitch_delay)
        f0, v = self._octave_guard(p, sal, spec) if self.octave_guard else p.decode_with_voicing(sal)
        return self._repair_creak(sal[0], spec, f0[0], v[0])

    def _repair_creak(
        self, sal: torch.Tensor, spec: torch.Tensor, f0: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Creak repair on m new frames: sal [m, bins], spec [m, F], f0 and v [m] -> (f0, v). Fixed shapes and no host
        reads (recordable). Its state runs on while it is off, so it can be switched on mid-word."""
        if self.cr is None:
            z = f0.new_zeros(1)
            self.cr = (z, z + 999.0, z - 99.0, z.clone(), z + 99.0, z - 99.0)
        pitch, age, top, still, floor, peak = self.cr
        dark, level = _creak_levels(spec)
        share = ((sal.sum(-1) / CREAK_SUM_FULL - CREAK_SUM[0]) / (CREAK_SUM[1] - CREAK_SUM[0])).clamp(0.0, 1.0)
        share = share * ((dark - CREAK_DARK_DB[0]) / (CREAK_DARK_DB[1] - CREAK_DARK_DB[0])).clamp(0.0, 1.0)
        more = (share * share * (3.0 - 2.0 * share)).to(v.dtype)
        fs, vv = [], []
        for t in range(f0.shape[0]):
            f, c, lv = f0[t : t + 1], v[t : t + 1], level[t : t + 1]
            peak = torch.maximum(peak - CREAK_SHUT_FADE_DB, lv)
            shut = peak - lv > CREAK_SHUT_DB  # only the tracker's own confidence counts
            c = torch.where((f > 0) & ~shut, torch.maximum(c, more[t : t + 1]), c)
            top = torch.maximum(top - 0.03, lv)
            sure = (f > 0) & (c > CREAK_SURE)
            rise = torch.where(sure, 0.0, CREAK_FLOOR_RISE_DB)  # a held note says nothing about the room
            floor = torch.where(lv > CREAK_SILENT_DB, torch.minimum(floor + rise, lv), floor)
            room = torch.minimum(floor, top - 2.0 * CREAK_FLOOR_DB) + CREAK_FLOOR_DB  # never near the speech: a stream may start in a word
            voice = (dark[t : t + 1] > CREAK_BRIDGE_DARK_DB) & (lv > top - CREAK_BRIDGE_DROP_DB) & (lv > room) & ~shut
            still = torch.where(~voice & (f <= 0), still + 1.0, torch.zeros_like(still))
            forget = still >= CREAK_QUIET  # the next sound starts afresh
            age = torch.where(sure, torch.zeros_like(age), torch.where(forget, torch.full_like(age, 999.0), (age + 1.0).clamp_max(999.0)))
            bridge = ~sure & voice & (pitch > 0) & (age <= CREAK_FRAMES)
            fade = ((CREAK_FRAMES + 1.0 - age) / 4.0).clamp(0.0, 1.0)
            fs.append(torch.where(bridge, pitch, f))
            vv.append(torch.where(bridge, torch.maximum(c, (CREAK_VOICING * fade).to(c.dtype)), c))
            leap = (pitch <= 0) | ((12.0 * torch.log2(f.clamp_min(1.0) / pitch.clamp_min(1.0))).abs() > 3.0)
            kept = torch.where(forget | (age > CREAK_FRAMES), torch.zeros_like(pitch), pitch)
            pitch = torch.where(sure, torch.where(leap, f, (pitch * f).clamp_min(0.0).sqrt()), kept)
        on = self.creak_repair > 0
        self.cr = (pitch, age, top, still, floor, peak)
        return torch.where(on, torch.cat(fs), f0), torch.where(on, torch.cat(vv), v)

    def _octave_guard(self, p, sal: torch.Tensor, spec: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """p.decode_with_voicing with the octave guard: sal [1, m, bins] -> (F0 [1, m], voicing [1, m]). Fixed shapes
        and no host reads (recordable). Voicing comes from the frame's strongest salience, as without the guard.
        When ``spec`` [m, _OG_NFFT//2+1] is given, ~1-octave drops whose spectrum shows depressed odd harmonics (1f and
        3f vs 2f and 4f) are lifted to 2*f_max even if the tracker suppressed salience at 2*f_max."""
        from causalvc.pitch import voicing_from_peak

        bins = sal.shape[-1]
        if self.og is None:
            z = sal.new_zeros(1)
            self.og = (z, z.clone(), z.clone())  # pitch (Hz), bin, guarded frames in a row
        prev_f, prev_c, run = self.og
        peak, centre = sal.max(dim=-1)  # [1, m]
        arange = torch.arange(bins, device=sal.device)
        win = torch.arange(9, device=sal.device)
        padded = F.pad(sal, (4, 4))
        idx_max = centre[..., None] + win
        local_max = padded.gather(-1, idx_max)
        f_max_all = 10.0 * 2.0 ** (((local_max * p.cents[idx_max]).sum(-1) / local_max.sum(-1).clamp_min(1e-9)) / 1200.0)
        sub_ok_all = _is_subharmonic_frames(spec, f_max_all[0])[None] if spec is not None else None
        out = []
        for t in range(sal.shape[1]):
            s, pt, ct = sal[:, t], peak[:, t], centre[:, t]
            voiced = pt > p.thr
            near = (arange[None] - prev_c[:, None]).abs() <= GUARD_BINS
            hp, hc = torch.where(near, s, torch.full_like(s, -1.0)).max(dim=-1)
            f_max = f_max_all[:, t]
            fall = 12.0 * torch.log2(prev_f.clamp_min(1.0) / f_max)
            use_sal = voiced & (prev_f > 0) & (fall > GUARD_DROP_ST) & (hp >= GUARD_SHARE * pt) & (hp > p.thr) & (run < GUARD_MAX)
            ch_sal = torch.where(use_sal, hc, ct)
            f = 10.0 * 2.0 ** (self._bin_cents(p, padded[:, t], ch_sal, win) / 1200.0)
            if sub_ok_all is not None:
                use_sub = (
                    voiced
                    & (prev_f > 0)
                    & (fall >= GUARD_OCT_MIN_ST)
                    & (fall <= GUARD_OCT_MAX_ST)
                    & (run < GUARD_MAX)
                    & (~use_sal)
                    & sub_ok_all[:, t]
                )
                f = torch.where(use_sub, 2.0 * f_max, f)
                ch = torch.where(use_sub, (ct + 60).clamp_max(bins - 1), ch_sal)
                guarded = use_sal | use_sub
            else:
                ch = ch_sal
                guarded = use_sal
            f = torch.where(voiced, f, torch.zeros_like(f))
            out.append(f)
            prev_f, prev_c = f, torch.where(voiced, ch.to(prev_c.dtype), torch.zeros_like(prev_c))
            run = torch.where(guarded, run + 1, torch.zeros_like(run))
        self.og = (prev_f, prev_c, run)
        return torch.stack(out, dim=-1), voicing_from_peak(peak, p.thr)

    @staticmethod
    def _bin_cents(p, padded: torch.Tensor, c: torch.Tensor, win: torch.Tensor) -> torch.Tensor:
        """The salience-weighted pitch (cents) of the 9 bins around bin c, as decode_with_voicing reads a peak."""
        idx = c[:, None] + win
        local = padded.gather(-1, idx)
        return (local * p.cents[idx]).sum(-1) / local.sum(-1).clamp_min(1e-9)

    def _pitch(self, wav16: torch.Tensor, m: int) -> torch.Tensor:
        return self._pitch_with_voicing(wav16, m)[0]

    # ---- decoder ---------------------------------------------------------

    def _features(
        self,
        content: torch.Tensor,
        f0: torch.Tensor,
        loud: torch.Tensor,
        g: torch.Tensor,
        tn: torch.Tensor | None = None,
        voicing: torch.Tensor | None = None,
        loud_fast: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """content [m, 768], f0 [m], loud [m] for the new frames -> hidden [1, D, m]."""
        d = self.dec
        x = d.content(content[None]) + d.pitch_embed(f0[None]) + d.loud((loud[None, :, None] + 40.0) / 20.0)
        if d.f0_proj is not None:
            rv = d.register_vec(f0[None], None if voicing is None else voicing[None]).to(d.f0_proj.weight.dtype)
            x = x + d.f0_proj(rv)
        if tn is not None:
            t_emb = d.tone((tn[None] / 10.0).to(d.tone.weight.dtype))
            if d.expressive:
                t_emb = t_emb * d.tone_gate(loud[None])[..., None].to(t_emb.dtype)
            x = x + t_emb
        x = x.transpose(1, 2)
        for i, b in enumerate(d.blocks):
            y = self._cconv(b.dw, x, ("d.b", i)).transpose(1, 2) + b.cond(g)[:, None]
            x = x + b.fc2(F.gelu(b.fc1(b.norm(y)))).transpose(1, 2)
        if "h" in d.smooth_in:
            z = self._hist("d.h", x, 1)
            x = (z[..., 1:] + z[..., :-1]) / 2
        # as Decoder.features does for smooth_in "g", with the frame before this block from the last one; at
        # strength 0 (switched off) it leaves x exactly as it is
        hz, fz, lz = self._hist("d.g", x, 1), self._hist("d.gf", f0[None].float(), 1), self._hist("d.gl", loud[None].float(), 1)
        if loud_fast is not None:
            lfz = self._hist("d.glf", loud_fast[None].float(), 1)
            x = gate_hidden(
                x,
                f0[None],
                loud[None],
                prev=(hz[..., :1], fz[:, :1], lz[:, :1], lfz[:, :1]),
                alpha=self.hidden_gate,
                loud_fast=loud_fast[None],
            )
        else:
            x = gate_hidden(x, f0[None], loud[None], prev=(hz[..., :1], fz[:, :1], lz[:, :1]), alpha=self.hidden_gate)
        return x

    def _run_mrf_block(self, i: int, j: int, r, x: torch.Tensor) -> torch.Tensor:
        """One residual block inside upsample stage `i`."""
        y = x
        if r.a1 is not None:
            for k, (c1, c2, a1, a2) in enumerate(zip(r.c1, r.c2, r.a1, r.a2)):
                t = self._cconv(c1, self._aa_act(a1, y, ("g.a", i, j, k, 1)), ("g.r", i, j, k, 1))
                y = y + self._cconv(c2, self._aa_act(a2, t, ("g.a", i, j, k, 2)), ("g.r", i, j, k, 2))
        elif r.s1 is not None:
            for k, (c1, c2, s1, s2) in enumerate(zip(r.c1, r.c2, r.s1, r.s2)):
                t = self._cconv(c1, s1(y), ("g.r", i, j, k, 1))
                y = y + self._cconv(c2, s2(t), ("g.r", i, j, k, 2))
        elif getattr(r, "soft", None) is not None:
            for k, (c1, c2) in enumerate(zip(r.c1, r.c2)):
                t = self._cconv(c1, r.soft(y), ("g.r", i, j, k, 1))
                y = y + self._cconv(c2, r.soft(t), ("g.r", i, j, k, 2))
        else:
            for k, (c1, c2) in enumerate(zip(r.c1, r.c2)):
                t = self._cconv(c1, F.leaky_relu(y, 0.1), ("g.r", i, j, k, 1))
                y = y + self._cconv(c2, F.leaky_relu(t, 0.1), ("g.r", i, j, k, 2))
        return y

    def _stage_src(self, i: int, src, exc: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Excitation projection for upsample stage `i` (independent of `u` and its LPF)."""
        d = self.dec
        if d.exc == "multirate":
            e_i = d.source.stage_excitation(exc, d.stage_rates[i], d.stage_rem[i]).to(dtype)
            return self._cconv(src, e_i, ("g.src", i))
        if d.exc == "bandlimit":
            return src(d.limit(exc[:, :-1], exc[:, -1:], d.stage_rates[i]).to(dtype))
        return src(exc)

    def _generate(self, h: torch.Tensor, g: torch.Tensor, exc: torch.Tensor, reg: torch.Tensor | None = None,
                  s_open: torch.Tensor | None = None) -> torch.Tensor:
        """hidden [1, D, m] and excitation [1, C, m * FRAME] for the same frames -> waveform [m * FRAME]. `s_open` [m]
        (0..1 per frame): how far to open the trained upsampler filter where the app swapped in a tighter one."""
        d = self.dec
        gs = getattr(self, "_graph_streams", None)
        x = self._cconv(d.pre, h, "g.pre") + d.pre_cond(g)[..., None]
        if d.reg_cond is not None and reg is not None:
            x = x + d.reg_cond(reg.to(d.reg_cond.weight.dtype)).transpose(1, 2)
        for i, (up, src, res) in enumerate(zip(d.ups, d.src, d.res)):
            if gs is not None:
                s0, s1 = gs[0], gs[1]
                ev_src_f = torch.cuda.Event()
                ev_src_j = torch.cuda.Event()
                ev_src_f.record(s0)
                s1.wait_event(ev_src_f)
                with torch.cuda.stream(s1):
                    s_i = self._stage_src(i, src, exc, x.dtype)
                    ev_src_j.record(s1)
            if d.pre_acts is None:
                x = F.leaky_relu(x, 0.1)
            elif isinstance(d.pre_acts[i], AntiAliasAct):  # aa_filter 3: its filters carry history across blocks
                x = self._aa_act(d.pre_acts[i], x, ("g.pre", i))
            else:
                x = d.pre_acts[i](x)
            z = self._hist(("g.up", i), x, 1)  # output hop depends on this frame and the one before
            if up.linear:
                u = self._cconv(up.post_conv, up.upsample_linear(x, z), ("g.upconv", i))
            else:
                u = up.conv(z)[..., up.stride : z.shape[-1] * up.stride]
                wide = getattr(up, "lpf_trained", None) if s_open is not None else None
                if wide is not None:  # "s" filter: fade to the trained filter where s_open says (S_TREBLE_DB)
                    tight = self._lpf(up.lpf, u, ("g.uplpf", i))
                    w = self._lpf(wide, u, ("g.uplpfw", i))
                    lag = self._s_delay(up.lpf, wide, d.stage_rates[i])
                    if lag:
                        w = self._hist(("g.uplpfd", i), w, lag)[..., : w.shape[-1]]
                    u = torch.lerp(tight, w, self._s_ramp(s_open, u.shape[-1] // s_open.shape[0], ("s.last", i)).to(u.dtype))
                elif up.lpf is not None:
                    u = self._lpf(up.lpf, u, ("g.uplpf", i))
            if gs is not None:
                gs[0].wait_event(ev_src_j)
            else:
                s_i = self._stage_src(i, src, exc, x.dtype)
            x = u + s_i
            if gs is not None and len(res) > 1:
                s0 = gs[0]
                ev_mrf_f = torch.cuda.Event()
                ev_mrf_f.record(s0)
                ys: list[torch.Tensor] = [None] * len(res)  # type: ignore[list-item]
                join_evs: list[torch.cuda.Event] = []
                for j, r in enumerate(res):
                    st = gs[j % len(gs)]
                    if st is not s0:
                        st.wait_event(ev_mrf_f)
                    with torch.cuda.stream(st):
                        ys[j] = self._run_mrf_block(i, j, r, x)
                        if st is not s0:
                            ev_j = torch.cuda.Event()
                            ev_j.record(st)
                            join_evs.append(ev_j)
                for ev_j in join_evs:
                    s0.wait_event(ev_j)
                out = ys[0]
                for y in ys[1:]:
                    out = out + y
                x = out / len(res)
            else:
                out = 0
                for j, r in enumerate(res):
                    out = out + self._run_mrf_block(i, j, r, x)
                x = out / len(res)
        if d.post_act is None:
            xp = F.leaky_relu(x, 0.1)
        elif isinstance(d.post_act, AntiAliasAct):
            xp = self._aa_act(d.post_act, x, "g.post_act")
        else:
            xp = d.post_act(x)
        return torch.tanh(self._cconv(d.post, xp, "g.post"))[0, 0]

    # ---- one block -------------------------------------------------------

    # ---- rough-moment repair (ADR 0005) -----------------------------------

    def _rough_repair(
        self,
        buf,
        raw_f0,
        m: int,
        D: int,
        tn,
        v,
        loud,
        next_f0: torch.Tensor | None = None,
        next_v: torch.Tensor | None = None,
        end_limit: torch.Tensor | None = None,
        loud_fast: torch.Tensor | None = None,
        next_loud: torch.Tensor | None = None,
        next_loud_fast: torch.Tensor | None = None,
    ):
        """This block's frames with rough moments repaired: a voiced frame that is rough, or next to a rough one,
        blends toward the tone and voicing of the last clean frame (an anchor: voiced, periodicity >= CLEAN_FROM,
        confident voicing, no rough or flap neighbour) when that is at most REPAIR_BACK frames old. Blend strength
        ramps via smoothstep over raw voicing (REPAIR_V_LO..REPAIR_V_HI) so near-unvoiced / bogus-pitch glottal spikes
        are never slammed to full voicing, and sharp voiced flaps (nearest-cycle step >= REPAIR_FLAP_DB confirmed by
        2-cycle step >= REPAIR_FLAP_LOUD_DB) neither trigger repair nor pollute anchors. State is kept in place
        (recorded graphs)."""
        if self.rp is None:
            z = raw_f0.new_zeros(1)
            t = raw_f0.new_zeros(2)
            # tone, voicing, loudness, age, prev_flag (0=clean, 1=flap, 2=rough), loud_fast_prev, loud_prev
            self.rp = (t, z.clone(), z.clone(), z + 1e3, z.clone(), z - 100.0, z - 100.0)
        t_a, v_a, l_a, age, rough_prev, ln_prev, lps_prev = self.rp
        n = buf.shape[0]
        k = torch.arange(m + 1, device=buf.device, dtype=torch.float32)
        centres = n - (D + m - k) * FRAME + FRAME // 2  # frames first .. first + m (the one after: a neighbour)
        f0n = torch.cat([raw_f0, raw_f0[-1:] if next_f0 is None else next_f0])
        shift_start = self.parallel_clean if end_limit is not None else None
        per = periodicity_frames(buf, centres, f0n, end_limit=end_limit, shift_start=shift_start)
        voiced = f0n > 0
        if next_f0 is None:
            # The frame after the block has no pitch yet (it borrows the last frame's): where its level falls more than
            # 6 dB below that frame's, the voice is ending there, not turning rough.
            tail = buf[int(n - D * FRAME) : int(n - (D - 1) * FRAME)]
            last = buf[int(n - (D + 1) * FRAME) : int(n - D * FRAME)]
            ending = tail.pow(2).mean() < 0.25 * last.pow(2).mean()
            voiced = torch.cat([voiced[:m], voiced[m:] & ~ending])
        rough = voiced & (per < ROUGH_BELOW)
        if ROUGH_TREBLE_DB < float("inf"):  # z, v, zh, th: hiss, not roughness
            rough = rough & (treble_ratio_frames(buf, centres, end_limit=end_limit) < ROUGH_TREBLE_DB)
        ln = loud if loud_fast is None else loud_fast
        ln_p = torch.cat([ln_prev.to(ln.dtype), ln[:-1]])
        lps_p = torch.cat([lps_prev.to(loud.dtype), loud[:-1]])
        d_fast = (ln.float() - ln_p.float()).abs()
        d_loud = (loud.float() - lps_p.float()).abs()
        is_flap = (d_fast >= REPAIR_FLAP_DB) & (d_loud >= REPAIR_FLAP_LOUD_DB)
        if next_loud_fast is not None:
            d_fast_m = (next_loud_fast.float() - ln[-1:].float()).abs()
            lps_m = next_loud if next_loud is not None else next_loud_fast
            d_loud_m = (lps_m.float() - loud[-1:].float()).abs()
            is_flap_m = (d_fast_m >= REPAIR_FLAP_DB) & (d_loud_m >= REPAIR_FLAP_LOUD_DB)
        else:
            is_flap_m = torch.zeros_like(rough[m:])
        # Flaps veto repair AND block adjacent frames from anchoring (tone() spans two frames via a 20 ms Hann window).
        flap = torch.cat([is_flap, is_flap_m])
        bad = rough | flap
        rough_trig = rough & ~flap
        prev = torch.cat([rough_prev > 1.5, rough_trig[: m - 1]])
        prev_bad = torch.cat([rough_prev > 0.5, bad[: m - 1]])
        target = voiced[:m] & (prev | rough_trig[:m] | rough_trig[1:]) & ~is_flap
        anchor = (
            voiced[:m]
            & ~(prev_bad | bad[:m] | bad[1:])
            & (per[:m] >= CLEAN_FROM)
            & (v[:m].float() >= REPAIR_V_HI)
        )
        t_out, v_out = [], []
        for j in range(m):
            ok = target[j] & (age[0] < REPAIR_BACK)
            if REPAIR_GATE_DB > 0:
                ok = ok & (loud[j] >= l_a[0] - REPAIR_GATE_DB)
            w = _repair_weight(v[j], ok)
            v_out.append(torch.lerp(v[j], v_a[0].to(v.dtype), w.to(v.dtype)))
            if tn is not None:
                t_out.append(torch.lerp(tn[j], t_a.to(tn.dtype), w.to(tn.dtype)))
            a = anchor[j]
            v_a = torch.where(a, v[j].reshape(1).to(v_a.dtype), v_a)
            l_a = torch.where(a, loud[j].reshape(1).to(l_a.dtype), l_a)
            if tn is not None:
                t_a = torch.where(a, tn[j].to(t_a.dtype), t_a)
            age = torch.where(a, torch.zeros_like(age), age + 1)
        state_flag = (bad[m - 1 : m].float() + rough_trig[m - 1 : m].float()).to(rough_prev.dtype)
        self.rp = (t_a, v_a, l_a, age, state_flag, ln[m - 1 : m].to(ln_prev.dtype), loud[m - 1 : m].to(lps_prev.dtype))
        tn_res = torch.stack(t_out) if tn is not None else None
        v_res = torch.stack(v_out)
        if next_v is not None:
            # Provisional repaired voicing for frame first + m so glide="next" does not jump at block edges during creak.
            ok_nxt = voiced[m] & (rough_trig[m - 1] | rough_trig[m]) & (~is_flap_m[0]) & (age[0] < REPAIR_BACK)
            if REPAIR_GATE_DB > 0:
                l_nxt = loud[m - 1] if next_loud is None else next_loud[0]
                ok_nxt = ok_nxt & (l_nxt >= l_a[0] - REPAIR_GATE_DB)
            wn = _repair_weight(next_v[0], ok_nxt)
            nxt_v_res = torch.lerp(next_v[0], v_a[0].to(next_v.dtype), wn.to(next_v.dtype)).reshape(1)
            return tn_res, v_res, nxt_v_res
        return tn_res, v_res

    # ---- recorded graph --------------------------------------------------

    def _slots(self) -> list[torch.Tensor]:
        """Every tensor the stream carries from one block to the next."""
        late = [] if self.pending_h is None else [self.pending_h]
        aper = [self.prev_ap, self.pending_ap, self.breath_white] if self.dec.source.aper else []
        rp = [] if self.rp is None else list(self.rp)
        og = [] if self.og is None else list(self.og)
        cr = [] if self.cr is None else list(self.cr)
        return [
            self.tail, self.clean_tail, self.gate_tail, self.gate_last,
            self.phase, self.prev_f0, self.smooth_state, self.curve_state, self.tone_state,
            self.pending_raw_f0, self.pending_f0, self.pending_v, *late, *aper, *rp, *og, *cr, *self.steps,
            *(self.st[k] for k in self.keys),
        ]

    def _put(self, slots: list[torch.Tensor]) -> None:
        (
            self.tail, self.clean_tail, self.gate_tail, self.gate_last,
            self.phase, self.prev_f0, self.smooth_state, self.curve_state,
            self.tone_state, self.pending_raw_f0, self.pending_f0, self.pending_v,
        ) = slots[:12]
        i = 12
        if self.pending_h is not None:
            self.pending_h, i = slots[i], i + 1
        if self.dec.source.aper:
            self.prev_ap, self.pending_ap, self.breath_white = slots[i : i + 3]
            i += 3
        if self.rp is not None:
            self.rp, i = tuple(slots[i : i + len(self.rp)]), i + len(self.rp)
        if self.og is not None:
            self.og, i = tuple(slots[i : i + 3]), i + 3
        if self.cr is not None:
            self.cr, i = tuple(slots[i : i + len(self.cr)]), i + len(self.cr)
        n = len(self.steps)
        self.steps = list(slots[i : i + n])
        for k, t in zip(self.keys, slots[i + n :]):
            self.st[k] = t

    def _step_in_place(self) -> torch.Tensor:
        """One block from `self.inp` (+ optional parallel clean/gate inputs), updating state in place."""
        out = self._process(self.inp, self.clean_inp, self.gate_inp)
        for old, new in zip(self.static, self._slots()):
            if new is not old:  # in slot order: a slot that moved (the encoder steps) is read before it is overwritten
                old.copy_(new)
        self._put(self.static)
        return out

    @torch.inference_mode()
    def prewarm(self, n: int) -> None:
        """Warm every history buffer and build static state slots for blocks of n samples.

        Runs purely eager ops (no CUDA graph capture), so a background thread can call it
        while another voice keeps converting live audio on the same GPU.
        """
        self.graph = None
        self.graph_multistream = False
        self.reset()
        self._prewarmed_n = None
        if not self.graphs:
            return
        try:
            with torch.cuda.device(self.device):
                silence = torch.zeros(32 * FRAME, device=self.device)  # blocks short enough for the rotary table
                for _ in range(13):  # four seconds: fills the encoder's 3-second attention window completely
                    self._process(silence)
                for _ in range(3):  # settle the encoder step list to this block length
                    self._process(torch.zeros(n, device=self.device))
                self.keys = sorted(self.st, key=repr)
                self.static = [t.clone() for t in self._slots()]
                self._put(self.static)
                self.snapshot, self.snapshot_frames = [t.clone() for t in self.static], self.frames
                self.inp = torch.zeros(n, device=self.device)
                self.clean_inp = torch.zeros(n, device=self.device)
                self.gate_inp = torch.ones(n // FRAME, device=self.device)
                for _ in range(2):
                    self._step_in_place()
                self._prewarmed_n = n
        except Exception as error:
            print(f"CUDA graph not used: {error}", flush=True)
            self.graph, self.graphs, self._prewarmed_n, self.graph_multistream = None, False, None, False
            self.reset()

    def _capture_on_streams(self, side: torch.cuda.Stream, streams: tuple[torch.cuda.Stream, ...] | None) -> tuple[torch.cuda.CUDAGraph, torch.Tensor]:
        """Warm up cuBLAS/cuDNN handles on `streams` and record one in-place step into a CUDA graph."""
        self._graph_streams = streams
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(side):
                self._step_in_place()
                side.synchronize()
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    out = self._step_in_place()
                finally:
                    graph.capture_end()
            side.synchronize()
            return graph, out
        finally:
            self._graph_streams = None

    @torch.inference_mode()
    def capture(self, n: int) -> None:
        """Record the CUDA graph for blocks of n samples (fast: ~5 ms when already prewarmed)."""
        if not self.graphs:
            self.reset()
            return
        if getattr(self, "_prewarmed_n", None) != n:
            self.prewarm(n)
            if not self.graphs:
                return
        try:
            with torch.cuda.device(self.device):
                # All on a side stream, so the default stream (another voice converting live audio
                # during a hot swap) never waits on this. capture_begin/end directly, not
                # torch.cuda.graph(), which first empties the allocator's cache and syncs the device.
                # thread_local: only this thread is held to capture's rules.
                side = torch.cuda.Stream(self.device)
                side.wait_stream(torch.cuda.current_stream(self.device))
                use_multi = (
                    os.environ.get("CAUSALVC_GRAPH_MULTISTREAM", "1") not in ("0", "off", "false")
                    and getattr(torch.version, "hip", None) is None
                )
                graph = out = None
                captured_multi = False
                if use_multi:
                    try:
                        aux = (side, torch.cuda.Stream(self.device), torch.cuda.Stream(self.device))
                        graph, out = self._capture_on_streams(side, aux)
                        captured_multi = True
                    except Exception as error:
                        print(f"Multi-stream CUDA graph fallback to single-stream: {error}", flush=True)
                        # Restore static slots and rebind model references cleanly before single-stream fallback.
                        with torch.cuda.stream(side):
                            for buf, start in zip(self.static, self.snapshot):
                                buf.copy_(start)
                        self._put(self.static)
                        self.frames = self.snapshot_frames
                        graph = None
                if graph is None:
                    graph, out = self._capture_on_streams(side, None)
                self.graph, self.out, self.graph_n, self.graph_multistream = graph, out, n, captured_multi
        except Exception as error:  # a GPU or driver that cannot record: carry on without
            print(f"CUDA graph not used: {error}", flush=True)
            self.graph, self.graphs, self.graph_multistream = None, False, False
        self.reset()

    @torch.inference_mode()
    def prepare(self, n: int) -> None:
        """Get ready for blocks of n samples; with `graphs`, record one block as a CUDA graph."""
        self.prewarm(n)
        self.capture(n)

    @torch.inference_mode()
    def copy_frontend_state(self, other: "FastStreamingVC") -> None:
        """Transfer live encoder, pitch-tracker, tone, and input-audio history from ``other`` in place.

        Keeps the new voice's recorded CUDA graph static buffer addresses intact so the very first
        block after a hot-swap already has full 3-second speech context (zero cold-start warble).
        """
        if not isinstance(other, FastStreamingVC):
            return
        same_enc = self._enc_sig == other._enc_sig and self.base_delay == other.base_delay
        same_pitch = self._pitch_sig == other._pitch_sig
        if self.tail.shape == other.tail.shape:
            self.tail.copy_(other.tail)
        if self.clean_tail.shape == other.clean_tail.shape:
            self.clean_tail.copy_(other.clean_tail)
        if self.gate_tail.shape == other.gate_tail.shape:
            self.gate_tail.copy_(other.gate_tail)
        self.gate_last.copy_(other.gate_last)
        if self.clean_shift == other.clean_shift:
            self.parallel_clean.copy_(other.parallel_clean)
        else:
            self.parallel_clean.zero_()
        self.phase.copy_(other.phase)
        self.tone_state.copy_(other.tone_state)
        if same_pitch:
            self.smooth_state.copy_(other.smooth_state)
            self.curve_state.copy_(other.curve_state)
            self.pending_raw_f0.copy_(other.pending_raw_f0)
            self.pending_v.copy_(other.pending_v)
            if self.pitch_ahead == other.pitch_ahead or (self.pitch_ahead and not other.late):
                self.pending_f0.copy_(other.pending_f0)
            else:
                self.pending_f0.zero_()
        else:
            self.smooth_state.zero_()
            self.curve_state.zero_()
            self.pending_raw_f0.zero_()
            self.pending_f0.zero_()
            self.pending_v.zero_()
        if self.dec.source.aper and other.dec.source.aper and self.pending_ap.shape == other.pending_ap.shape:
            self.prev_ap.copy_(other.prev_ap)
            self.pending_ap.copy_(other.pending_ap)
            if self.breath_white.shape == other.breath_white.shape:
                self.breath_white.copy_(other.breath_white)
        if same_enc and len(self.steps) == len(other.steps) and all(a.shape == b.shape for a, b in zip(self.steps, other.steps)):
            for dst, src in zip(self.steps, other.steps):
                dst.copy_(src)
        else:
            for dst in self.steps:
                dst.zero_()
        for k, dst in self.st.items():
            prefix = k[0] if isinstance(k, tuple) else k
            if isinstance(prefix, str) and prefix.startswith("e."):
                src = other.st.get(k) if same_enc else None
                dst.copy_(src) if (src is not None and src.shape == dst.shape) else dst.zero_()
            elif isinstance(prefix, str) and prefix.startswith("p."):
                src = other.st.get(k) if same_pitch else None
                dst.copy_(src) if (src is not None and src.shape == dst.shape) else dst.zero_()
        if self.rp is not None:  # this voice's last clean frame is stale now: no repair until a fresh one (in place)
            self.rp[3].fill_(1e3)
            self.rp[4].zero_()
            if other.rp is not None:
                self.rp[5].copy_(other.rp[5])
                self.rp[6].copy_(other.rp[6])
            else:
                self.rp[5].fill_(-100.0)
                self.rp[6].fill_(-100.0)
        if self.og is not None:  # pitch-tracker state, like the tracker's history above
            for dst, src in zip(self.og, (other.og if same_pitch else None) or (None,) * 3):
                dst.copy_(src) if src is not None else dst.zero_()
        if self.cr is not None:  # the loudness and the quiet are the microphone's, whatever the tracker; its pitch is not
            if other.cr is not None:
                for i in (2, 3, 4, 5):
                    self.cr[i].copy_(other.cr[i])
            if same_pitch and other.cr is not None:
                for i in (0, 1):
                    self.cr[i].copy_(other.cr[i])
            else:
                self.cr[0].zero_()
                self.cr[1].fill_(999.0)
        self.frames = other.frames if same_enc else 0

    @torch.inference_mode()
    def process(
        self,
        block: torch.Tensor,
        clean: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """[n] at 48 kHz (n a multiple of 480 at 100 Hz, 960 at 50 Hz) -> [n], delayed by `delay` frames.

        When ``clean`` (delayed by ``clean_shift`` frames, e.g. parallel RNNoise) is passed and ``clean_shift > 0``,
        raw ``block`` feeds the content encoder, pitch tracker, and octave guard while ``clean`` feeds loudness, tone,
        aperiodicity, rough repair, s_open, and (with optional per-frame ``gate`` in [0, 1]) pause/background-talker
        gating — absorbing the denoiser's 20 ms delay inside the model's lookahead with zero CUDA graph recapture.
        """
        use_clean = clean is not None and self.clean_shift > 0
        self.parallel_clean.fill_(1.0 if use_clean else 0.0)
        if self.graph is not None and block.shape[0] == self.graph_n:
            self.inp.copy_(block)
            if use_clean:
                self.clean_inp.copy_(clean)
                if gate is not None:
                    self.gate_inp.copy_(gate)
                else:
                    self.gate_inp.fill_(1.0)
            else:
                self.gate_inp.fill_(1.0)
            with torch.cuda.device(self.device):
                self.graph.replay()
            self.frames += self.graph_n // FRAME
            return self.out.clone()
        if self.graph is not None:  # a different block length: back to running block by block
            self.graph = None
            self.graph_multistream = False
            self.reset()
        return self._process(block, clean if use_clean else None, gate if use_clean else None)

    def _content_frames(self, wav16: torch.Tensor, m: int, D: int, first: int) -> torch.Tensor:
        """Encode new frames and assemble `[m, 768]` content vectors (disjoint from pitch/acoustic state)."""
        if self.hop100:
            for step in self._encode(wav16[-(240 + 160 * m) :], m):
                self.steps.append(step)
            self.steps = self.steps[-(m + D + 1) :]
            newest = self.frames - 1
            zero = self.steps[0].new_zeros(self.steps[0].shape)
            content = []
            for f in range(first, first + m):
                back = newest - (f + self.enc.lookahead)
                content.append(self.steps[-1 - back] if f >= 0 and 0 <= back < len(self.steps) else zero)
            content = torch.stack(content)
            if self.index is not None and (self.graphs or (self._index_active and self.rate > 0)):
                content = torch.lerp(content, lookup(content, self.index, self.index_unit, mask=self.index_mask), self.index_rate)
            return content
        for step in self._encode(wav16[-(240 + 160 * m) :], m // 2):
            self.steps.append(step)
        self.steps = self.steps[-(m // 2 + 3) :]
        # Frame f is final now (f = frames - D - m .. frames - D - 1); it uses content frame f // 2,
        # which is encoder step f // 2 + lookahead. The newest step is frames // 2 - 1.
        newest = self.frames // 2 - 1
        zero = self.steps[0].new_zeros(self.steps[0].shape)
        smooth_c = "c" in self.dec.smooth_in
        s_lo = first // 2 - int(smooth_c)
        s_hi = (first + m - 1) // 2
        c50 = []
        for s_idx in range(s_lo, s_hi + 1):
            back = newest - (s_idx + self.enc.lookahead)  # how many steps before the newest
            c50.append(self.steps[-1 - back] if s_idx >= 0 and 0 <= back < len(self.steps) else zero)
        c50_t = torch.stack(c50)
        if self.index is not None and (self.graphs or (self._index_active and self.rate > 0)):
            c50_t = torch.lerp(c50_t, lookup(c50_t, self.index, self.index_unit, mask=self.index_mask), self.index_rate)
        content = []
        for f in range(first, first + m):
            if f < 0:
                content.append(zero)
            elif smooth_c and f % 2 == 0 and f > 0:
                content.append(0.5 * (c50_t[f // 2 - s_lo] + c50_t[f // 2 - 1 - s_lo]))
            else:
                content.append(c50_t[f // 2 - s_lo])
        return torch.stack(content)

    def _acoustic_and_excitation(
        self,
        wav16: torch.Tensor,
        fbuf: torch.Tensor,
        m: int,
        D: int,
        first: int,
        end_limit: torch.Tensor | None,
        frame_gate: torch.Tensor | None,
        nxt_gate: torch.Tensor | None,
    ):
        """Pitch, loudness, tone, aperiodicity, rough repair, s_open, and Source excitation (disjoint from encoder)."""
        new_raw_f0, new_v = self._pitch_with_voicing(wav16[-(self._pitch_lead + 160 * m) :], m)
        p_first = first + self.pitch_ahead
        if p_first < 0:  # before any real frame is final the old runtime's history is silence too
            valid = torch.arange(p_first, p_first + m, device=new_raw_f0.device) >= 0
            new_raw_f0 = torch.where(valid, new_raw_f0, torch.zeros_like(new_raw_f0))
            new_v = torch.where(valid, new_v, torch.zeros_like(new_v))
        f0_s, self.smooth_state = smooth_f0(new_raw_f0, self.smooth_state)
        f0_c, self.curve_state = apply_pitch_curve(
            f0_s, self.pitch_lut, self.curve_pivot, self.curve_enabled, self.curve_state
        )
        if self.pitch_ahead:
            # Pitch ran 1 frame ahead of base_delay: prepend the previous block's trailing frame so frames
            # [first .. first + m - 1] AND their glide target [first + m] are ready together (zero late stall).
            raw_f0_all = torch.cat([self.pending_raw_f0, new_raw_f0])
            f0_c_all = torch.cat([self.pending_f0, f0_c])
            v_all = torch.cat([self.pending_v, new_v])
            self.pending_raw_f0, self.pending_f0, self.pending_v = new_raw_f0[-1:], f0_c[-1:], new_v[-1:]
            f0_all = (
                map_f0_tensor(f0_c_all, self.pmap)
                if self.graphs
                else map_f0(f0_c_all, self.ratio, self.offset, self.ceiling, self.keep, self.floor, self.floor_keep)
            )
            raw_f0, nxt_raw_f0 = raw_f0_all[:m], raw_f0_all[-1:]
            f0, nxt_f0 = f0_all[:m], f0_all[-1:]
            v, nxt_v = v_all[:m], v_all[-1:]
            update_pitch_meter(self.meter_f0, f0_s, f0_all[1:])
        else:
            raw_f0, nxt_raw_f0 = new_raw_f0, None
            v, nxt_v = new_v, None
            f0 = (
                map_f0_tensor(f0_c, self.pmap)
                if self.graphs
                else map_f0(f0_c, self.ratio, self.offset, self.ceiling, self.keep, self.floor, self.floor_keep)
            )
            nxt_f0 = None
            self.pending_raw_f0 = new_raw_f0[-1:]
            if not self.late:
                self.pending_f0, self.pending_v = f0_c[-1:], new_v[-1:]
            update_pitch_meter(self.meter_f0, f0_s, f0)
        if D >= 1:
            # Include frame first + m (always inside valid clean audio when clean_shift > 0 since D >= 3) so rough
            # repair has exact lookahead loudness for both pitch_ahead=1 and pitch_ahead=0 (block-size invariant).
            f0_ext = raw_f0_all if self.pitch_ahead else torch.cat([raw_f0, raw_f0[-1:]])
            l_slice = fbuf[None, fbuf.shape[0] - (D + m) * FRAME - PS_LOOKBACK : fbuf.shape[0] - (D - 1) * FRAME]
            loud_all = pitch_sync_loudness(l_slice, f0_ext[None], prepadded=True)[0]
            loud_fast_all = pitch_sync_loudness(l_slice, f0_ext[None], prepadded=True, nearest=True)[0]
            loud, nxt_loud = loud_all[:m], loud_all[-1:]
            loud_fast, nxt_loud_fast = loud_fast_all[:m], loud_fast_all[-1:]
        else:
            l_slice = fbuf[None, fbuf.shape[0] - (D + m) * FRAME - PS_LOOKBACK : fbuf.shape[0] - D * FRAME]
            loud = pitch_sync_loudness(l_slice, raw_f0[None], prepadded=True)[0]
            loud_fast = pitch_sync_loudness(l_slice, raw_f0[None], prepadded=True, nearest=True)[0]
            nxt_loud = nxt_loud_fast = None

        tn = None
        if self.dec.tone is not None:  # each frame's tone is measured over it and the frame before
            raw_tn = tone(fbuf[None, fbuf.shape[0] - (D + m + 1) * FRAME : fbuf.shape[0] - D * FRAME])[0, 1:]
            tn, self.tone_state = normalize_tone(raw_tn, loud, raw_f0, self.tone_state, self.tone_ref)
        use_v = self.dec.expressive
        use_ap = bool(self.dec.source.aper)
        ap = nxt_ap = None
        if use_ap and self.dec.source.steady_breath:  # the source ignores the input's breathiness: nothing to measure
            ap = fbuf.new_ones(m, self.dec.source.aper)
            nxt_ap = fbuf.new_ones(1, self.dec.source.aper) if self.pitch_ahead else None
        elif use_ap and self.pitch_ahead:
            ap_all = aperiodicity(
                fbuf[None, fbuf.shape[0] - (D + m) * FRAME - AP_LOOKBACK : fbuf.shape[0] - (D - 1) * FRAME],
                raw_f0_all[None],
                causal=True,
                edges=self.dec.source.breath_edges,
                prepadded=True,
            )[0]
            ap, nxt_ap = ap_all[:m], ap_all[-1:]
        elif use_ap:
            ap = aperiodicity(
                fbuf[None, fbuf.shape[0] - (D + m) * FRAME - AP_LOOKBACK : fbuf.shape[0] - D * FRAME],
                raw_f0[None],
                causal=True,
                edges=self.dec.source.breath_edges,
                prepadded=True,
            )[0]
        if self.rough_repair:
            rr_res = self._rough_repair(
                fbuf,
                raw_f0,
                m,
                D,
                tn,
                v,
                loud,
                next_f0=nxt_raw_f0,
                next_v=nxt_v,
                end_limit=end_limit,
                loud_fast=loud_fast,
                next_loud=nxt_loud,
                next_loud_fast=nxt_loud_fast,
            )
            if nxt_v is not None:
                tn, v, nxt_v = rr_res
            else:
                tn, v = rr_res
        if frame_gate is not None:
            # In parallel-clean mode, softly mute raw-pitch voicing only during RNNoise-silenced pauses (-66..-56 dB),
            # and mute f0/voicing when the user's clean-path NoiseGate is closed (< 0.15) without double-attenuating
            # partial gate attack ramps (loudness from gated_clean already carries the smooth NoiseGate envelope).
            loud_mask = ((loud - (-66.0)) / 10.0).clamp(0.0, 1.0)
            v_scale = torch.lerp(torch.ones_like(loud_mask), loud_mask, self.parallel_clean)
            gate_open = (frame_gate / 0.15).clamp(0.0, 1.0)
            nxt_open = (nxt_gate / 0.15).clamp(0.0, 1.0)
            v = v * v_scale * gate_open
            f0 = torch.where(frame_gate > 0.01, f0, torch.zeros_like(f0))
            if nxt_v is not None:
                nxt_v = nxt_v * nxt_open
            if nxt_f0 is not None:
                nxt_f0 = torch.where(nxt_gate > 0.01, nxt_f0, torch.zeros_like(nxt_f0))
        s_open = None
        if self.s_filter and any(getattr(up, "lpf_trained", None) is not None for up in self.dec.ups):
            s_open = self._s_open(
                fbuf, raw_f0, v, m, D, use_v, next_f0=nxt_raw_f0, next_v=nxt_v, end_limit=end_limit
            )
        if self.late:  # the excitation of a frame needs the next frame's pitch, so the waveform runs one frame behind
            f0_e = torch.cat([self.pending_f0, f0[:-1]])
            v_e = torch.cat([self.pending_v, v[:-1]]) if use_v else None
            ap_e = torch.cat([self.pending_ap, ap[:-1]], dim=0) if use_ap else None
            exc = self.dec.source(
                f0_e[None],
                self.phase,
                nxt=f0[-1:],
                voicing=None if v_e is None else v_e[None],
                nxt_v=v[-1:] if use_v else None,
                ap=None if ap_e is None else ap_e[None],
                nxt_ap=ap[-1:] if use_ap else None,
                breath_state=self.breath_white if use_ap else None,
            )
            self.pending_f0, self.pending_v = f0[-1:], v[-1:]
            if use_ap:
                self.pending_ap = ap[-1:]
            reg = self.dec.register_vec(f0_e[None], None if v_e is None else v_e[None]) if self.dec.reg_cond is not None else None
        elif self.pitch_ahead:
            exc = self.dec.source(
                f0[None],
                self.phase,
                nxt=nxt_f0,
                voicing=v[None] if use_v else None,
                nxt_v=nxt_v if use_v else None,
                ap=None if ap is None else ap[None],
                nxt_ap=nxt_ap if use_ap else None,
                breath_state=self.breath_white if use_ap else None,
            )
            reg = self.dec.register_vec(f0[None], v[None] if use_v else None) if self.dec.reg_cond is not None else None
        else:
            exc = self.dec.source(
                f0[None],
                self.phase,
                self.prev_f0,
                voicing=v[None] if use_v else None,
                ap=None if ap is None else ap[None],
                prev_ap=self.prev_ap if use_ap else None,
                breath_state=self.breath_white if use_ap else None,
            )
            reg = self.dec.register_vec(f0[None], v[None] if use_v else None) if self.dec.reg_cond is not None else None
        self.phase, self.prev_f0 = self.dec.source.last_phase, f0[-1:]
        if use_ap:
            self.prev_ap = ap[-1:]
            self.breath_white = self.dec.source.last_breath_white
        return f0, loud, loud_fast, tn, v, use_v, s_open, exc, reg

    def _process(
        self,
        block: torch.Tensor,
        clean: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        m = block.shape[0] // FRAME
        assert block.shape[0] == m * FRAME and m >= 1 and (self.hop100 or m % 2 == 0)
        D = self.base_delay
        buf = torch.cat([self.tail, block.to(self.device)])
        self.tail = buf[-TAIL:]
        self.frames += m

        end_limit = None
        frame_gate = nxt_gate = out_gate = None
        if self.clean_shift > 0:
            shift_f = self.clean_shift
            shift_s = shift_f * FRAME
            n_blk = block.shape[0]
            raw_delayed = buf[-(n_blk + shift_s) : -shift_s]
            c_blk = raw_delayed if clean is None else torch.where(self.parallel_clean > 0.5, clean.to(self.device), raw_delayed)
            cbuf = torch.cat([self.clean_tail, c_blk])
            self.clean_tail = cbuf[-TAIL:]
            # Align cbuf (which ends shift_s samples earlier than buf) onto buf's exact sample indices.
            c_aligned = torch.cat([cbuf[shift_s:], cbuf.new_zeros(shift_s)])
            fbuf = torch.where(self.parallel_clean > 0.5, c_aligned, buf)
            end_limit = buf.shape[0] - shift_s * self.parallel_clean
            ones_g = buf.new_ones(m)
            g_blk = ones_g if gate is None else torch.where(self.parallel_clean > 0.5, gate.to(self.device).clamp(0.0, 1.0), ones_g)
            gbuf = torch.cat([self.gate_tail, g_blk])
            self.gate_tail = gbuf[-(TAIL // FRAME) :]
            D_c = D - shift_f
            g_len = gbuf.shape[0]
            frame_gate = gbuf[g_len - (D_c + m) : g_len - D_c]
            nxt_gate = gbuf[g_len - D_c : g_len - D_c + 1]
            out_gate = gbuf[g_len - (D_c + m + self.late) : g_len - (D_c + self.late)]
            # 1-frame lookahead gate (already in gbuf since D_c >= 1) so the output mute opens BEFORE word onset.
            out_gate_ahead = gbuf[g_len - (D_c + m + self.late - 1) : g_len - (D_c + self.late - 1)]
        else:
            fbuf = buf
            out_gate_ahead = None

        wav16 = self.resample(buf[None])[0]
        first = self.frames - D - m
        g = self.dec.speaker(self.spk)
        gs = getattr(self, "_graph_streams", None)
        if gs is not None:
            # Overlap the content encoder on gs[0] with pitch + acoustic features + Source on gs[1].
            s0, s1 = gs[0], gs[1]
            ev_fork = torch.cuda.Event()
            ev_join = torch.cuda.Event()
            ev_fork.record(s0)
            s1.wait_event(ev_fork)
            with torch.cuda.stream(s1):
                f0, loud, loud_fast, tn, v, use_v, s_open, exc, reg = self._acoustic_and_excitation(
                    wav16, fbuf, m, D, first, end_limit, frame_gate, nxt_gate
                )
                ev_join.record(s1)
            content = self._content_frames(wav16, m, D, first)
            s0.wait_event(ev_join)
        else:
            content = self._content_frames(wav16, m, D, first)
            f0, loud, loud_fast, tn, v, use_v, s_open, exc, reg = self._acoustic_and_excitation(
                wav16, fbuf, m, D, first, end_limit, frame_gate, nxt_gate
            )
        h = self._features(content, f0, loud, g, tn, v if use_v else None, loud_fast=loud_fast)
        if self.late:
            held = h.new_zeros(1, h.shape[1], 1) if self.pending_h is None else self.pending_h
            h, self.pending_h = torch.cat([held, h[..., :-1]], dim=-1), h[..., -1:]
        out = self._generate(h, g, exc, reg=reg, s_open=s_open)
        if out_gate is not None:
            out_open = (torch.maximum(out_gate, out_gate_ahead) / 0.15).clamp(0.0, 1.0)
            before = torch.cat([self.gate_last, out_open[:-1]])
            t_ramp = torch.arange(1, FRAME + 1, device=out.device, dtype=out.dtype) / FRAME
            gate_wav = (before[:, None] + (out_open - before)[:, None] * t_ramp[None]).flatten()
            self.gate_last = out_open[-1:]
            out = out * gate_wav
        return out


def streaming(decoder: str | dict, pitch: str, device: str = "cuda:0", encoder: str | None = None, level: float | None = None,
              graphs: bool = False):
    """The fastest runtime that handles this decoder."""
    cfg = decoder["cfg"] if isinstance(decoder, dict) else torch.load(open_part(decoder), map_location="cpu", weights_only=True)["cfg"]
    plain = (
        not cfg.get("lookahead")
        and set(cfg.get("smooth_in", "")) <= {"c", "p", "h", "g"}
        and not cfg.get("mel_cond")
        and cfg.get("exc", "full") in ("full", "bandlimit", "multirate")
    )
    if plain and level is None:
        return FastStreamingVC(decoder, pitch, device, encoder, graphs=graphs)
    from causalvc.stream import StreamingVC

    return StreamingVC(decoder, pitch, device, encoder, level=level)
