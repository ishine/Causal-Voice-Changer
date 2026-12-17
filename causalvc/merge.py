"""Merge voices: a weighted average of their decoders' weights.

    PYTHONPATH=$PWD .venv/bin/python -m causalvc.merge OUT.cvc A.cvc=60 B.cvc=40

Every voice built in the training window is fine-tuned from the same base decoder, so
their weights stay close enough that an average between them is a voice too: the
result moves smoothly from one to the other as the shares change (as with RVC model
merging). The voice is in all of the decoder's weights, not only its speaker vector,
so every weight is averaged.

Voices can be merged when their decoders have the same layout (the same settings and
the same weights) and they use the same content encoder and pitch tracker: the shared
ones, or an identical file of their own. ``family`` says which voices go together,
reading only a few kilobytes of each file.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

from causalvc import voice as voice_files
from causalvc.decoder.filters import effective_cfg


class MergeError(ValueError):
    """Voices that cannot be merged, with the reason."""


#: A checkpoint's data.pkl holds its structure and settings, not its tensors: tens of kB.
PICKLE_MAX_BYTES = 64 << 20


class _Stub:
    """Stands in for every object the metadata reader refuses to build."""

    def __init__(self, *args, **kwargs):
        pass


class _MetadataUnpickler(pickle.Unpickler):
    """Reads a torch checkpoint's structure without building anything: tensors become stubs
    and their bytes are never read, but plain values (the settings) and key names survive.
    (After RVC-model-merger's probe_checkpoint.)"""

    def find_class(self, module, name):
        return OrderedDict if (module, name) == ("collections", "OrderedDict") else _Stub

    def persistent_load(self, pid):
        return None


def _metadata(archive: zipfile.ZipFile) -> dict:
    """The decoder checkpoint's object graph minus its tensors."""
    with archive.open(voice_files.CVC_DECODER) as member, zipfile.ZipFile(member) as decoder:
        pkl = next(name for name in decoder.namelist() if name.endswith("data.pkl"))
        data = _MetadataUnpickler(io.BytesIO(voice_files.read_member(decoder, pkl, PICKLE_MAX_BYTES))).load()
    if not isinstance(data, dict) or not isinstance(data.get("generator"), dict):
        raise MergeError("not a decoder checkpoint")
    return data


def family(path) -> str | None:
    """A key that is equal for voices that can be merged with each other, or None for a file
    that cannot be merged (not a .cvc, or unreadable)."""
    path = Path(path)
    if not voice_files.is_cvc(path):
        return None
    try:
        with zipfile.ZipFile(path) as archive:
            data = _metadata(archive)
            # A voice's own encoder or pitch tracker must be the same file in every voice merged:
            # the zip's checksum and size of that member identify it without reading it.
            parts = {}
            for key, member in voice_files.CVC_PARTS.items():
                try:
                    info = archive.getinfo(member)
                    parts[key] = f"{info.CRC:08x}-{info.file_size}"
                except KeyError:
                    parts[key] = "shared"
    except (OSError, zipfile.BadZipFile, KeyError, StopIteration, pickle.UnpicklingError, EOFError,
            AttributeError, MergeError, ValueError):
        return None
    # v4.5 voices built before and after the tighter filter run the same way, so they merge (decoder.filters).
    layout = {"cfg": effective_cfg(data.get("cfg")), "weights": sorted(data["generator"]), "parts": parts}
    return hashlib.sha1(json.dumps(layout, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _decoder(path: Path) -> tuple[dict, dict]:
    import torch

    meta = voice_files.read_cvc(path)
    with zipfile.ZipFile(path) as archive:
        checkpoint = torch.load(io.BytesIO(voice_files.read_member(archive, voice_files.CVC_DECODER)), map_location="cpu",
                                weights_only=True)
    return meta, checkpoint


def _index_counts(lengths: dict[str, int], shares: dict[str, float]) -> dict[str, int]:
    """Whole frame counts per index key adding up to the largest index (largest-remainder rounding)."""
    size, total = max(lengths.values()), sum(shares.values())
    exact = {key: size * shares[key] / total for key in lengths}
    counts = {key: int(value) for key, value in exact.items()}
    for key in sorted(exact, key=lambda k: exact[k] - counts[k], reverse=True)[: size - sum(counts.values())]:
        counts[key] += 1
    return {key: min(lengths[key], max(1, counts[key])) for key in lengths}


def merged_index(voices) -> bytes | None:
    """The index for a merge of `voices` ((path, strength) pairs): each different index among them
    contributes frames in proportion to its voices' strengths (checkpoints of one voice share theirs,
    so their strengths add up), as many in all as the largest index has. Voices without an index
    leave the shares to the others. None when none of them has one."""
    import torch

    indexes, shares = {}, {}
    for path, strength in voices:
        if float(strength) <= 0:
            continue
        with zipfile.ZipFile(path) as archive:
            try:
                info = archive.getinfo(voice_files.CVC_INDEX)
            except KeyError:
                continue
            key = f"{info.CRC:08x}-{info.file_size}"
            indexes.setdefault(key, voice_files.read_member(archive, voice_files.CVC_INDEX))
            shares[key] = shares.get(key, 0.0) + float(strength)
    if len(indexes) <= 1:
        return next(iter(indexes.values()), None)
    frames = {key: torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)["frames"] for key, data in indexes.items()}
    counts = _index_counts({key: len(f) for key, f in frames.items()}, shares)
    picked = []
    for key, f in frames.items():
        # An even random subset: index frames are k-means centres, so a subset still spans the voice, more coarsely.
        order = torch.randperm(len(f), generator=torch.Generator().manual_seed(0))[: counts[key]]
        picked.append(f[order.sort().values])
    buffer = io.BytesIO()
    torch.save({"frames": torch.cat(picked)}, buffer)
    return buffer.getvalue()


class MergeSession:
    """Cached source voices for live in-memory weight, tone, and index blending.

    Produces the exact same decoder weights (including weight-norm re-normalization of averaged
    ``(g, v)`` pairs), ``tone_ref``, and merged index as ``merge()``, updating a live streaming
    decoder's GPU/CPU tensors in place so recorded CUDA graphs keep replaying with zero reload.
    """

    def __init__(self, paths: list[Path], device: str = "cpu"):
        import torch

        self.paths = tuple(Path(path) for path in paths)
        if len(self.paths) < 2:
            raise MergeError("Choose at least two voices to preview a merge.")
        families = {family(path) for path in self.paths}
        if None in families:
            raise MergeError("Only .cvc voices can be merged.")
        if len(families) > 1:
            raise MergeError("These voices cannot be merged: they were built differently (another base or settings).")
        self.family_id = next(iter(families))

        metas, ckpts = [], []
        index_keys: list[str | None] = []
        raw_indexes: dict[str, torch.Tensor] = {}
        for path in self.paths:
            meta, ckpt = _decoder(path)
            metas.append(meta)
            ckpts.append(ckpt)
            with zipfile.ZipFile(path) as archive:
                try:
                    info = archive.getinfo(voice_files.CVC_INDEX)
                except KeyError:
                    index_keys.append(None)
                else:
                    key = f"{info.CRC:08x}-{info.file_size}"
                    index_keys.append(key)
                    if key not in raw_indexes:
                        raw_indexes[key] = torch.load(io.BytesIO(voice_files.read_member(archive, voice_files.CVC_INDEX)),
                                                      map_location="cpu", weights_only=True)["frames"]

        first_gen = ckpts[0]["generator"]
        float_keys = [k for k, v in first_gen.items() if v.is_floating_point()]
        for meta, ckpt in zip(metas[1:], ckpts[1:]):
            for k in float_keys:
                if k not in ckpt["generator"] or ckpt["generator"][k].shape != first_gen[k].shape:
                    raise MergeError(f"{meta['name']} has a different shape for {k}.")

        self.first_meta = metas[0]
        self.cfg = effective_cfg(ckpts[0].get("cfg")) if isinstance(ckpts[0].get("cfg"), dict) else ckpts[0].get("cfg")
        self._template = {k: v for k, v in ckpts[0].items() if k != "generator"}
        self._non_float = {k: v.clone() for k, v in first_gen.items() if not v.is_floating_point()}
        self._dtypes = {k: first_gen[k].dtype for k in float_keys}
        self.tone_refs: list[list[float] | None] = [ckpt.get("tone_ref") for ckpt in ckpts]
        self.index_keys = tuple(index_keys)

        # Keep source tensors on the target CUDA device when VRAM allows for ~2 ms live updates,
        # falling back cleanly to CPU if many voices are loaded or VRAM is tight.
        target = torch.device(device)
        if target.type == "cuda" and len(self.paths) <= 8:
            try:
                self.device = target
                self.float_weights = [
                    {k: ckpt["generator"][k].to(device=target, dtype=torch.float32) for k in float_keys}
                    for ckpt in ckpts
                ]
                self.indexes = self._build_index_cache(raw_indexes, target)
            except RuntimeError:
                torch.cuda.empty_cache()
                self.device = torch.device("cpu")
                self.float_weights = [
                    {k: ckpt["generator"][k].float().cpu() for k in float_keys} for ckpt in ckpts
                ]
                self.indexes = self._build_index_cache(raw_indexes, self.device)
        else:
            self.device = torch.device("cpu")
            self.float_weights = [{k: ckpt["generator"][k].float().cpu() for k in float_keys} for ckpt in ckpts]
            self.indexes = self._build_index_cache(raw_indexes, self.device)

        self.max_index_size = max((len(entry[0]) for entry in self.indexes.values()), default=0)
        self.index_dim = next(iter(self.indexes.values()))[0].shape[-1] if self.indexes else 0
        self.has_index = self.max_index_size > 0
        self._stage_stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None

        # Populated by bind(vc) once the live streaming decoder is built.
        self._param_map: list[tuple[torch.nn.Parameter, str | None, tuple[str, str] | None]] = []
        self._staged_params: list[torch.Tensor] = []
        self._wn_g: list[torch.Tensor | None] = []
        self._wn_v: list[torch.Tensor | None] = []
        self._staged_tone: torch.Tensor | None = None
        self._staged_index: torch.Tensor | None = None
        self._staged_index_unit: torch.Tensor | None = None

    @staticmethod
    def _build_index_cache(raw_indexes: dict, device) -> dict:
        import torch

        cache = {}
        for key, frames in raw_indexes.items():
            f32 = frames.to(device=device, dtype=torch.float32)
            unit = torch.nn.functional.normalize(f32, dim=-1)
            perm = torch.randperm(len(f32), generator=torch.Generator().manual_seed(0)).to(device=device)
            cache[key] = (f32, unit, perm)
        return cache

    def _normalize_strengths(self, strengths: list[float]) -> list[tuple[int, float]]:
        if len(strengths) != len(self.paths):
            raise MergeError("Strength count does not match the preview voices.")
        active = [(i, float(s)) for i, s in enumerate(strengths) if float(s) > 0]
        if not active:
            raise MergeError("Give at least one voice a strength above zero.")
        total = sum(s for _, s in active)
        return [(i, s / total) for i, s in active]

    def blend_tone_ref(self, shares: list[tuple[int, float]]) -> list[float] | None:
        refs = [(self.tone_refs[i], share) for i, share in shares]
        if all(ref for ref, _ in refs):
            return [round(sum(ref[j] * share for ref, share in refs), 2) for j in range(len(refs[0][0]))]
        return None

    def _index_slices(self, shares: list[tuple[int, float]]) -> list[tuple[str, object]]:
        active_shares: dict[str, float] = {}
        for i, share in shares:
            key = self.index_keys[i]
            if key is not None:
                active_shares[key] = active_shares.get(key, 0.0) + share
        if not active_shares:
            return []
        if len(active_shares) == 1:
            return [(next(iter(active_shares)), None)]
        counts = _index_counts({k: len(self.indexes[k][0]) for k in active_shares}, active_shares)
        return [(k, self.indexes[k][2][: counts[k]].sort().values) for k in active_shares]

    def _fill_index_buffers(
        self,
        shares: list[tuple[int, float]],
        dst_frames,
        dst_unit=None,
    ) -> tuple[int, bool]:
        slices = self._index_slices(shares)
        if not slices:
            return 0, False
        offset = 0
        for key, idx in slices:
            frames, unit, _ = self.indexes[key]
            if idx is None:
                n = len(frames)
                dst_frames[offset : offset + n].copy_(frames)
                if dst_unit is not None:
                    dst_unit[offset : offset + n].copy_(unit)
            else:
                n = len(idx)
                dst_frames[offset : offset + n].copy_(frames.index_select(0, idx))
                if dst_unit is not None:
                    dst_unit[offset : offset + n].copy_(unit.index_select(0, idx))
            offset += n
        return offset, True

    def initial_checkpoint(self, strengths: list[float], speaker: str = "__merge_preview__"):
        """Build the initial in-memory checkpoint dict and padded index for creating the live voice."""
        import torch

        shares = self._normalize_strengths(strengths)
        with torch.no_grad():
            generator = dict(self._non_float)
            for k, dtype in self._dtypes.items():
                i0, w0 = shares[0]
                acc = self.float_weights[i0][k] * w0
                for i, w in shares[1:]:
                    acc = acc.add(self.float_weights[i][k], alpha=w)
                generator[k] = acc.to(device="cpu", dtype=dtype)
            merged = {**self._template, "generator": generator, "speakers": [speaker], "step": 0}
            if isinstance(self.cfg, dict):
                merged["cfg"] = dict(self.cfg)
            merged.pop("tone_ref", None)
            merged.pop("tone_ref_from", None)
            tone_ref = self.blend_tone_ref(shares)
            if tone_ref is not None:
                merged["tone_ref"] = tone_ref

            if not self.has_index:
                return merged, None, None, False
            idx_frames = torch.zeros(self.max_index_size, self.index_dim, dtype=torch.float32, device=self.device)
            active_len, active = self._fill_index_buffers(shares, idx_frames)
            mask = torch.zeros(self.max_index_size, dtype=torch.float32)
            if active_len < self.max_index_size:
                mask[active_len:].fill_(-1e4)
            return merged, idx_frames.cpu(), mask, active

    def bind(self, vc) -> None:
        """Map every weight of a live streaming decoder (parameters and buffers alike — PyTorch's
        ``remove_parametrizations(..., leave_parametrized=True)`` registers weight-normed tensors as
        buffers once ``requires_grad_(False)`` is set) and allocate reusable staging buffers."""
        import torch

        param_map = []
        staged_params = []
        wn_g = []
        wn_v = []
        ref_weights = self.float_weights[0]
        matched_keys: set[str] = set()

        for name, tensor in (*vc.dec.named_parameters(), *vc.dec.named_buffers()):
            if name in ref_weights:
                param_map.append((tensor, name, None))
                staged_params.append(torch.empty(tensor.shape, dtype=torch.float32, device=self.device))
                wn_g.append(None)
                wn_v.append(None)
                matched_keys.add(name)
            elif name.endswith(".weight"):
                prefix = name[: -len(".weight")]
                k0 = f"{prefix}.parametrizations.weight.original0"
                k1 = f"{prefix}.parametrizations.weight.original1"
                if k0 in ref_weights and k1 in ref_weights:
                    param_map.append((tensor, None, (k0, k1)))
                    staged_params.append(torch.empty(tensor.shape, dtype=torch.float32, device=self.device))
                    wn_g.append(torch.empty_like(ref_weights[k0]))
                    wn_v.append(torch.empty_like(ref_weights[k1]))
                    matched_keys.add(k0)
                    matched_keys.add(k1)

        missing = set(ref_weights) - matched_keys
        if missing:
            sample = ", ".join(sorted(missing)[:4])
            raise MergeError(f"Live decoder is missing {len(missing)} source weight(s) (e.g. {sample}).")

        self._param_map = param_map
        self._staged_params = staged_params
        self._wn_g = wn_g
        self._wn_v = wn_v
        self._staged_tone = torch.empty(2, dtype=torch.float32, device=self.device)
        if self.has_index:
            self._staged_index = torch.zeros(self.max_index_size, self.index_dim, dtype=torch.float32, device=self.device)
            self._staged_index_unit = torch.zeros(
                self.max_index_size, self.index_dim, dtype=torch.float32, device=self.device
            )

    def stage(self, strengths: list[float]) -> tuple[int, bool]:
        """Compute blended weights, tone_ref, and index into staging buffers (safe outside audio lock)."""
        import torch
        from causalvc.stream import REF_TONE

        shares = self._normalize_strengths(strengths)
        stream_ctx = torch.cuda.stream(self._stage_stream) if self._stage_stream is not None else _nullcontext()
        with torch.no_grad(), stream_ctx:
            i0, w0 = shares[0]
            rest = shares[1:]
            src0 = self.float_weights[i0]
            for (_, key, wn), dst, g_buf, v_buf in zip(self._param_map, self._staged_params, self._wn_g, self._wn_v):
                if wn is None:
                    torch.mul(src0[key], w0, out=dst)
                    for i, w in rest:
                        dst.add_(self.float_weights[i][key], alpha=w)
                else:
                    k0, k1 = wn
                    torch.mul(src0[k0], w0, out=g_buf)
                    torch.mul(src0[k1], w0, out=v_buf)
                    for i, w in rest:
                        src = self.float_weights[i]
                        g_buf.add_(src[k0], alpha=w)
                        v_buf.add_(src[k1], alpha=w)
                    dst.copy_(torch._weight_norm(v_buf, g_buf, 0))
            tone_ref = self.blend_tone_ref(shares)
            tone_vals = REF_TONE if tone_ref is None else tone_ref
            self._staged_tone.copy_(torch.tensor(tone_vals, dtype=torch.float32))
            if self.has_index:
                return self._fill_index_buffers(shares, self._staged_index, self._staged_index_unit)
            return 0, False

    def commit(self, vc, staged_info: tuple[int, bool]) -> bool:
        """Copy staged weights, tone_ref, and index into the live decoder in place (call under audio lock)."""
        import torch

        active_len, has_active_index = staged_info
        with torch.no_grad():
            if self._stage_stream is not None:
                torch.cuda.current_stream(self.device).wait_stream(self._stage_stream)
            for (param, _, _), src in zip(self._param_map, self._staged_params):
                param.copy_(src)
            if getattr(vc, "tone_ref", None) is not None and self._staged_tone is not None:
                vc.tone_ref.copy_(self._staged_tone)
            if self.has_index and hasattr(vc, "update_index_in_place"):
                vc.update_index_in_place(
                    self._staged_index[:active_len] if active_len > 0 else None,
                    self._staged_index_unit[:active_len] if active_len > 0 else None,
                    active_len,
                    active=has_active_index,
                )
        return has_active_index


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def merge(voices: list[tuple[Path, float]], target, name: str, settings: bytes | None = None) -> Path:
    """Write the weighted average of ``voices`` ((path, strength) pairs; the strengths are
    shares, so 60 and 40 is the same as 3 and 2) to ``target`` as a .cvc named ``name``.
    The first voice's own encoder or pitch tracker, if any, goes along (all must share it)."""
    import torch

    voices = [(Path(path), float(strength)) for path, strength in voices if float(strength) > 0]
    if len(voices) < 2:
        raise MergeError("Choose at least two voices with a strength above zero.")
    families = {family(path) for path, _ in voices}
    if None in families:
        raise MergeError("Only .cvc voices can be merged.")
    if len(families) > 1:
        raise MergeError("These voices cannot be merged: they were built differently (another base or settings).")
    total = sum(strength for _, strength in voices)
    first_meta, first = _decoder(voices[0][0])
    sums = {key: torch.zeros_like(value, dtype=torch.float32) for key, value in first["generator"].items()
            if value.is_floating_point()}
    sources, refs, recipes, estimated = [], [], [], False
    for path, strength in voices:
        meta, checkpoint = _decoder(path)
        share = strength / total
        sources.append({"name": meta["name"], "share": round(share, 4)})
        refs.append((checkpoint.get("tone_ref"), share))
        estimated = estimated or checkpoint.get("tone_ref_from") == "estimate"
        build = meta.get("build") if isinstance(meta.get("build"), dict) else {}
        recipes.append(int(build.get("recipe", 0)) if str(build.get("recipe", 0)).isdigit() else 0)
        for key, accumulated in sums.items():
            value = checkpoint["generator"][key]
            if value.shape != accumulated.shape:
                raise MergeError(f"{meta['name']} has a different shape for {key}.")
            accumulated += value.float() * share
    generator = {key: sums[key].to(value.dtype) if key in sums else value
                 for key, value in first["generator"].items()}
    merged = {**first, "generator": generator, "speakers": [name], "step": 0, "merged": sources}
    if isinstance(first.get("cfg"), dict):
        merged["cfg"] = effective_cfg(first["cfg"])  # the filter all its voices run with
    merged.pop("tone_ref", None)  # the merge's own tone: its voices' tones, weighted as they are (if all have one)
    merged.pop("tone_ref_from", None)
    if all(ref for ref, _ in refs):
        merged["tone_ref"] = [round(sum(ref[i] * share for ref, share in refs), 2) for i in range(len(refs[0][0]))]
        merged["tone_ref_from"] = "estimate" if estimated else "recordings"
    buffer = io.BytesIO()
    torch.save(merged, buffer)
    parts = {}
    with zipfile.ZipFile(voices[0][0]) as archive:
        staged = Path(target).with_name(f".{Path(target).name}.parts")
        for key, member in voice_files.CVC_PARTS.items():
            if member in archive.namelist():
                staged.mkdir(parents=True, exist_ok=True)
                parts[key] = staged / member
                parts[key].write_bytes(voice_files.read_member(archive, member))
    try:
        return voice_files.write_cvc(target, name, name, buffer.getvalue(), settings, first_meta.get("runtime"), parts,
                                     merged_index(voices), build={"recipe": min(recipes)} if min(recipes) > 0 else None)
    finally:
        for path in parts.values():
            path.unlink(missing_ok=True)
        if parts:
            next(iter(parts.values())).parent.rmdir()


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 3:
        sys.exit(__doc__.split("\n\n")[1])
    target, voices = Path(args[0]), []
    for item in args[1:]:
        path, _, strength = item.rpartition("=")
        voices.append((Path(path or item), float(strength) if path else 1.0))
    written = merge(voices, target, voice_files.voice_name(target))
    print(f"wrote {written}")


if __name__ == "__main__":
    main()
