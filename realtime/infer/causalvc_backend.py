"""A CausalVC voice for the realtime engine.

It converts each block as it arrives and its output is already continuous
across blocks.  A voice is a folder in ``models/`` holding its description and
its decoder, as written when a voice is built:

    MyVoice-10000s/
      MyVoice-10000s.causalvc.json     {"decoder": "decoder.pt", "speaker": "MyVoice"}
      decoder.pt

The folder is self-contained (see ``causalvc.voice``); the content encoder and
pitch tracker every voice shares come with the project's base.  ``"runtime":
"classic"`` in the description selects the original runtime, which recomputes
its whole window every block.
"""

import os
import sys

import torch

#: A voice file (.cvc), or an older voice folder's description (the second spelling is the
#: project's earlier name and still loads).
SUFFIXES = (".cvc", ".causalvc.json", ".nextvc.json")
#: Blocks are multiples of 10 ms (480 samples) at 100 Hz, or 20 ms (960 samples) at 50 Hz.
SAMPLE_RATE = 48000
#: The repository this app is part of (the folder above realtime/).
REPOSITORY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BLOCK_MULTIPLE = 480
BLOCK_MULTIPLE_50HZ = 960


def is_causalvc(model_path):
    return str(model_path).endswith(SUFFIXES)


class CausalVC:
    is_causalvc = True
    tgt_sr = SAMPLE_RATE

    def __init__(
        self,
        key,
        model_path,
        device,
        pitch_offset=0.0,
        pitch_ceiling=0.0,
        pitch_ceiling_keep=1.0,
        pitch_floor=0.0,
        pitch_floor_keep=1.0,
        cuda_graphs=False,
        index_rate=0.0,
        pitch_curve_mode="off",
        pitch_curve_strength=0.35,
        pitch_curve_pivot_hz=120.0,
        pitch_curve_points=None,
        vowel_smoothing=None,
        content_look_back=0.0,
        creak_repair=True,
        merge_session=None,
        merge_strengths=None,
    ):
        if REPOSITORY not in sys.path:  # the causalvc package, when it is not installed in this environment
            sys.path.insert(0, REPOSITORY)
        from causalvc.stream import DELAY
        from causalvc.voice import load, open_part

        # Paths in the description are looked for beside it first, so a voice folder works wherever it is copied.
        if merge_session is not None:
            spec = load(merge_session.paths[0])
            self.speaker = "__merge_preview__"
            decoder_src, idx_frames, idx_mask, idx_active = merge_session.initial_checkpoint(
                merge_strengths, speaker=self.speaker
            )
        else:
            spec = load(model_path)
            self.speaker = spec["speaker"]
            decoder_src = spec["decoder"]
            idx_frames = idx_mask = None
            idx_active = True
        if spec["runtime"] == "classic":  # the original runtime, which recomputes its whole window every block
            from causalvc.stream import StreamingVC

            self.vc = StreamingVC(decoder_src, spec["pitch"], str(device), spec["encoder"])
        else:  # the cached runtime: same model, computes only what is new each block
            from causalvc.fast import streaming

            # cuda_graphs: replay each block's recorded kernels instead of launching them one by one.
            self.vc = streaming(decoder_src, spec["pitch"], str(device), spec["encoder"], graphs=cuda_graphs)
        if self.speaker not in self.vc.speakers:
            raise ValueError(f"{self.speaker} is not a voice of {spec['decoder']}")
        self.block_multiple = BLOCK_MULTIPLE if getattr(self.vc, "hop100", True) else BLOCK_MULTIPLE_50HZ
        self.delay_seconds = getattr(self.vc, "delay", DELAY) / 100.0
        self.parallel_clean_shift = int(getattr(self.vc, "clean_shift", 0))
        # The voice's index (content frames of its own audio), when its file carries one.
        if merge_session is not None:
            self.has_index = bool(merge_session.has_index)
            self.active_index = bool(idx_active)
            if idx_frames is not None:
                self.vc.set_index(idx_frames, mask=idx_mask, active=idx_active)
            merge_session.bind(self.vc)
        else:
            self.has_index = bool(spec.get("index"))
            self.active_index = self.has_index
            if self.has_index:
                self.vc.set_index(torch.load(open_part(spec["index"]), map_location="cpu", weights_only=True)["frames"])
        self.key = float(key)
        self.is_antialiased = bool(getattr(getattr(self.vc, "dec", None), "antialias", False))
        # v4.5 voices: a tighter filter on the 6 -> 24 kHz upsampler, so a high voice's lowest harmonics don't mirror
        # into 5.2-5.7 kHz (ADR 0002). The filter isn't stored in the voice, so its weights load as they are.
        dec = getattr(self.vc, "dec", None)
        if dec is not None and hasattr(dec, "set_ups_filter"):
            from causalvc.decoder.filters import tighter_ups_filter

            tighter = tighter_ups_filter(getattr(dec, "aa_ups_keep_hz", 0), getattr(dec, "aa_ups_taps", 0))
            if tighter:
                dec.set_ups_filter(*tighter)
                self.vc.reset()
        self.change_pitch_map(pitch_offset, pitch_ceiling, pitch_ceiling_keep, pitch_floor, pitch_floor_keep)
        self.change_pitch_curve(pitch_curve_mode, pitch_curve_strength, pitch_curve_pivot_hz, pitch_curve_points)
        self.change_index_rate(index_rate)
        self.change_look_back(content_look_back)
        # Gated hidden-frame smoothing is on unless told otherwise, for every voice (ADR 0002).
        self.default_smoothing = True
        self.change_vowel_smoothing(self.default_smoothing if vowel_smoothing is None else vowel_smoothing)
        self.change_creak_repair(creak_repair)

    def change_key(self, key):
        """Pitch shift in semitones; the stream carries on."""
        self.key = float(key)
        self._set_voice()

    def change_pitch_map(self, offset, ceiling, keep, floor=0.0, floor_keep=1.0):
        """The advanced pitch settings; the stream carries on."""
        self.pitch_offset, self.pitch_ceiling, self.pitch_ceiling_keep = float(offset), float(ceiling), float(keep)
        self.pitch_floor, self.pitch_floor_keep = float(floor), float(floor_keep)
        self._set_voice()

    def change_pitch_curve(self, mode="off", strength=0.35, pivot_hz=120.0, points=None):
        """Update the contour-split pitch curve in place; CUDA-graph safe."""
        self.pitch_curve_mode = str(mode)
        self.pitch_curve_strength = float(strength)
        self.pitch_curve_pivot_hz = float(pivot_hz)
        self.pitch_curve_points = points
        if hasattr(self.vc, "set_pitch_curve"):
            self.vc.set_pitch_curve(
                self.pitch_curve_mode,
                self.pitch_curve_strength,
                self.pitch_curve_pivot_hz,
                self.pitch_curve_points,
            )

    def latest_pitch_hz(self):
        """Most recent block's mean voiced (input_hz, output_hz); 0.0 when unvoiced."""
        if hasattr(self.vc, "latest_pitch_hz"):
            return self.vc.latest_pitch_hz()
        return 0.0, 0.0

    def change_vowel_smoothing(self, on):
        """Gated smoothing of held, voiced sounds on or off; the stream carries on."""
        self.vowel_smoothing = bool(on)
        if hasattr(self.vc, "set_hidden_gate"):
            self.vc.set_hidden_gate(self.vowel_smoothing)

    def change_creak_repair(self, on):
        """Carry the voice through vocal fry (FastStreamingVC.set_creak_repair) or not; the stream carries on."""
        self.creak_repair = bool(on)
        if hasattr(self.vc, "set_creak_repair"):
            self.vc.set_creak_repair(self.creak_repair)

    def change_look_back(self, seconds):
        """How far back the content encoder looks, in seconds (0 or more than it was trained with: all of it); the
        stream carries on. Shorter keeps long held notes steady."""
        self.content_look_back = float(seconds)
        if hasattr(self.vc, "set_look_back"):
            self.vc.set_look_back(self.content_look_back)

    def change_index_rate(self, rate):
        """How much of what is said is drawn from the voice's own audio (0-1); the stream carries on.
        Does nothing for a voice without an index."""
        self.index_rate = float(rate)
        self.vc.set_index_rate(self.index_rate)

    def _set_voice(self):
        self.vc.set_voice(
            self.speaker,
            self.key,
            self.pitch_offset,
            self.pitch_ceiling,
            self.pitch_ceiling_keep,
            self.pitch_floor,
            self.pitch_floor_keep,
        )

    def reset_stream_state(self):
        self.vc.reset()

    def process(self, block, clean=None, gate=None):
        """One block of 48 kHz mono samples (a torch tensor) -> the same length."""
        if clean is not None and self.parallel_clean_shift > 0:
            return self.vc.process(block, clean=clean, gate=gate)
        return self.vc.process(block)

    @property
    def uses_cuda_graph(self):
        return getattr(self.vc, "graph", None) is not None

    def warm(self, block_frame, record=True):
        """Run a few silent blocks of this length (and, with cuda_graphs, prewarm & optionally record one).
        With ``record`` False, prewarms every history buffer outside the audio lock so ``record()`` only
        needs a ~5 ms graph capture."""
        if hasattr(self.vc, "prewarm"):
            self.vc.prewarm(block_frame)
            if record:
                self.vc.capture(block_frame)
            return
        for _ in range(4):
            self.vc.process(torch.zeros(block_frame, device=self.vc.device))
        self.vc.reset()
        if record:
            self.record(block_frame)

    def record(self, block_frame):
        """Get ready for blocks of this length; with cuda_graphs, record one as a CUDA graph."""
        if hasattr(self.vc, "capture"):
            self.vc.capture(block_frame)
        elif hasattr(self.vc, "prepare"):
            self.vc.prepare(block_frame)

    def copy_frontend_state(self, other):
        """Transfer live encoder/pitch/tone/input history from ``other`` during a hot-swap."""
        if hasattr(self.vc, "copy_frontend_state") and hasattr(other, "vc"):
            self.vc.copy_frontend_state(other.vc)

    def apply_merge_staged(self, merge_session, staged_info):
        """Commit staged live-merge weights, tone_ref, and index in place (call under audio lock)."""
        self.active_index = bool(merge_session.commit(self.vc, staged_info))
        return self.active_index
