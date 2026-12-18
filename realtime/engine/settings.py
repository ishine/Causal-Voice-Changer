"""Engine settings, defaults, and their JSON persistence.

Global settings live in ``configs/engine.json``.  The per-voice settings
(gains, noise gate, pitch and the advanced pitch settings) live in ``configs/voice_settings.json``, by voice
name; a voice with none there starts from the ones it carries (the
``realtime_settings.json`` inside its .cvc, or in an older voice folder).

Every checkpoint of a voice (``models/Kira/Kira-1000s.cvc`` ...) shares the voice's entry,
which also remembers the checkpoint picked last when it is not the newest
(``VOICE_CHECKPOINT_KEY``).  Entries saved by checkpoint name before checkpoints were
grouped are left in the file; ``migrate_voice_settings`` copies one into the voice's entry.
"""

import json
import math
import os
from dataclasses import asdict, dataclass, field, fields

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs", "engine.json")
VOICE_SETTINGS_PATH = os.path.join(PROJECT_ROOT, "configs", "voice_settings.json")
PITCH_CURVES_PATH = os.path.join(PROJECT_ROOT, "configs", "pitch_curves.json")
DEFAULT_RECORDING_FOLDER = os.path.join(PROJECT_ROOT, "recordings")

INPUT_SOURCES = ("microphone", "file")
RECORDING_MODES = ("separate", "mix", "stereo")
#: Output-level indicator targets (tools/loudness.py TARGETS_LUFS).
LOUDNESS_TARGETS = ("voice_chat", "streaming")
#: Input noise reduction: Hushwire (Amazon Voice Focus, ~31 ms, 20 of them inside the voice's lookahead) or RNNoise (20 ms, all inside it).
INPUT_DENOISE_METHODS = ("hushwire", "rnnoise")
#: Hushwire's model sizes (tools.hushwire.VARIANTS), lightest first.
HUSHWIRE_MODELS = ("c10", "c20", "c50", "c100")
#: The largest pitch offset, in Hz, either way, and the highest pitch floor/ceiling (0 = off).
PITCH_OFFSET_LIMIT = 300.0
PITCH_FLOOR_LIMIT = 500.0
PITCH_CEILING_LIMIT = 1000.0
PITCH_BASELINE_RANGE = (50.0, 500.0)
PITCH_CURVE_MODES = ("off", "m2f", "f2m", "custom")
#: Maximum output formant shift in either direction, in semitones (0 = off).
FORMANT_SHIFT_LIMIT = 4.0
#: The gains (dB) and the pitch (semitones) either way: the apps' sliders. Kept here too, so a value from a file (a
#: shared voice's realtime_settings.json, an edited engine.json) can't be louder or further than the sliders reach.
GAIN_DB_LIMIT = 24.0
PITCH_LIMIT = 24.0
#: The advanced pitch settings, applied together (CausalVC.change_pitch_map).
PITCH_MAP_KEYS = ("pitch_offset_hz", "pitch_ceiling_hz", "pitch_ceiling_keep", "pitch_floor_hz", "pitch_floor_keep")
#: The pitch curve settings, applied together (CausalVC.change_pitch_curve).
PITCH_CURVE_KEYS = ("pitch_curve_mode", "pitch_curve_strength", "pitch_baseline_hz", "pitch_curve_points")


def default_pitch_curve_points():
    return [[-12.0, -12.0], [-6.0, -6.0], [0.0, 0.0], [6.0, 6.0], [12.0, 12.0]]


def sanitize_curve_points(value):
    """Validate, sort, clamp, deduplicate, and enforce monotonic y on custom curve points."""
    if not isinstance(value, (list, tuple)):
        raise SettingError("pitch_curve_points", "pitch_curve_points must be a list of [x, y] pairs")
    cleaned = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise SettingError("pitch_curve_points", "each curve point must be [x, y]")
        x, y = item[0], item[1]
        if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            raise SettingError("pitch_curve_points", "curve coordinates must be numbers")
        x, y = float(x), float(y)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise SettingError("pitch_curve_points", "curve coordinates must be finite")
        cleaned.append((max(-18.0, min(18.0, x)), max(-24.0, min(24.0, y))))
    if len(cleaned) < 2:
        return default_pitch_curve_points()
    cleaned.sort(key=lambda pt: pt[0])
    deduped = []
    for x, y in cleaned:
        if deduped and abs(x - deduped[-1][0]) < 0.25:
            deduped[-1][1] = y
        else:
            deduped.append([x, y])
    if len(deduped) < 2:
        return default_pitch_curve_points()
    for i in range(1, len(deduped)):
        if deduped[i][1] < deduped[i - 1][1]:
            deduped[i][1] = deduped[i - 1][1]
    return deduped
#: ASIO buffer sizes (samples) the app can ask the driver for; 0 keeps the driver's own setting.
ASIO_BUFFER_SIZES = (0, 32, 64, 96, 128, 192, 256, 512, 1024, 2048)
#: The longest shortcut text accepted ("Ctrl+Alt+Shift+Win+NumpadMultiply" is 33).
MONITOR_HOTKEY_MAX_LENGTH = 64

# Protocol name -> key in a voice's saved settings (voice_settings.json, realtime_settings.json).
#: content_look_back in seconds: shortest (the shortest look-back the shared encoder was trained at), and the top, which
#: means the encoder's whole trained window (1.8 s for the 100 Hz encoders every current voice uses; a 50 Hz encoder's
#: 3 s also counts as full at the top).
CONTENT_LOOK_BACK_RANGE = (0.3, 1.8)


def look_back_seconds(value: float) -> float:
    """The content_look_back setting as the voice takes it: 0 (the encoder's whole window) at the top of the range."""
    return 0.0 if value >= CONTENT_LOOK_BACK_RANGE[1] - 1e-6 else float(value)

MODEL_SETTING_FILE_KEYS = {
    "output_gain_db": "output_gain_db",
    "monitor_gain_db": "monitor_gain_db",
    "pitch": "pitch",
    "formant_shift": "formant_shift",
    "pitch_offset_hz": "pitch_offset_hz",
    "pitch_floor_hz": "pitch_floor_hz",
    "pitch_floor_keep": "pitch_floor_keep",
    "pitch_ceiling_hz": "pitch_ceiling_hz",
    "pitch_ceiling_keep": "pitch_ceiling_keep",
    "pitch_curve_mode": "pitch_curve_mode",
    "pitch_curve_strength": "pitch_curve_strength",
    "pitch_curve_points": "pitch_curve_points",
    "output_lpf": "output_lpf",
    "index_rate": "index_rate",
}
MODEL_SETTING_KEYS = tuple(MODEL_SETTING_FILE_KEYS)
#: The Model page's reset restores every per-voice setting.
RESETTABLE_MODEL_SETTING_KEYS = MODEL_SETTING_KEYS

# Settings that only matter when the next stream starts; changing one stops
# a running stream.
RESTART_SETTING_KEYS = frozenset(
    (
        "model_name",
        "gpu",
        "input_source",
        "input_device",
        "output_device",
        "monitor_device",
        "block_time",
        "asio_buffer",
        "cuda_graphs",
    )
)


@dataclass
class EngineSettings:
    # Global settings (engine.json).
    model_name: str = ""
    gpu: str = "auto"
    input_source: str = "microphone"
    input_device: str = ""
    output_device: str = ""
    monitor_device: str | None = None
    #: Silence the monitor without closing its device (live, so a shortcut can flip it mid-sentence).
    monitor_muted: bool = False
    #: The front ends' shortcut that flips ``monitor_muted``, such as "Ctrl+Alt+M"; empty is none.
    monitor_hotkey: str = ""
    #: Seconds of audio converted at a time; a multiple of 10 ms (20 ms for custom 50 Hz encoders).
    #: Delay is the model's 50 ms (60 ms at 50 Hz) plus one block. The output doesn't depend on the
    #: block length, so the shortest block the GPU keeps up with is best: 20 ms with Fast GPU replay
    #: (an RTX 5050 converts it in under 5 ms). Without replay, slower GPUs may need 40 ms or more.
    block_time: float = 0.02
    #: ASIO buffer size to ask the driver for, in samples; 0 keeps the driver's own setting.
    asio_buffer: int = 0
    #: Universal microphone noise gate threshold in dBFS (-60 = off).
    noise_gate_db: float = -60.0
    input_denoise: bool = False
    input_denoise_method: str = "hushwire"
    #: Which of Hushwire's models: c10 is the lightest on the CPU, c100 the most thorough.
    hushwire_model: str = "c20"
    #: Record each block's GPU work once and replay it (a CUDA graph): about half the time per block
    #: and far steadier. Falls back on its own where recording fails; off runs block by block.
    cuda_graphs: bool = True
    #: Stretch sudden treble in the middle of a word (a voice's 4-12 kHz band switching on within
    #: 2 ms, heard as a click) over a few milliseconds; adds 5 ms of delay. See tools/treble_softener.py. Off by
    #: default: worth its delay only on a voice that audibly clicks.
    soften_treble: bool = False
    #: What the output-level indicator aims for: voice chat (-21 LUFS) or
    #: streaming (-16 LUFS).
    loudness_target: str = "voice_chat"
    recording_folder: str = DEFAULT_RECORDING_FOLDER
    recording_mode: str = "separate"
    file_input_volume: float = 1.0
    #: Speaker's natural speaking pitch baseline (Hz) used as the pivot for pitch curves.
    pitch_baseline_hz: float = 120.0
    # Per-model settings (realtime_settings.json beside the model).
    input_gain_db: float = 0.0
    output_gain_db: float = 0.0
    monitor_gain_db: float = 0.0
    pitch: float = 0.0
    #: Output formant shift in semitones (-FORMANT_SHIFT_LIMIT..+FORMANT_SHIFT_LIMIT); 0 is off (0 ms delay).
    formant_shift: float = 0.0
    #: Hz added to the shifted pitch of voiced frames: output pitch = input * 2^(pitch/12) + this.
    pitch_offset_hz: float = 0.0
    #: Output pitch below which only ``pitch_floor_keep`` (0-1) of the drop is kept, in semitones; 0 is off.
    pitch_floor_hz: float = 0.0
    pitch_floor_keep: float = 0.25
    #: Output pitch above which only ``pitch_ceiling_keep`` (0-1) of the rise is kept, in semitones;
    #: 0 is no ceiling. Pulls down peaks while notes below it keep their intervals.
    pitch_ceiling_hz: float = 0.0
    pitch_ceiling_keep: float = 0.25
    #: Contour-split pitch expressiveness curve: "off", "m2f", "f2m", or "custom".
    pitch_curve_mode: str = "off"
    #: Preset strength for m2f/f2m (0..1; 0.35 = mild, 0.65 = medium, 1.0 = strong).
    pitch_curve_strength: float = 0.35
    #: Custom monotone control points [[in_st, out_st], ...] relative to pitch_baseline_hz.
    pitch_curve_points: list = field(default_factory=default_pitch_curve_points)
    #: 13 kHz stopband Chebyshev-II output low-pass (tames v4 high-end mirroring), refilling the band it
    #: removes with shaped noise (tools/air_fill.py). Per voice: unless a voice's settings choose it, on for voices
    #: whose decoder doesn't filter its own upsamplers (v4 and older), off for those that do (v4-aa, v4.5).
    output_lpf: bool = True
    #: How much of what is said is drawn from the voice's own audio (its index), 0-1; 0 is off.
    index_rate: float = 0.0
    #: Gated smoothing of the decoder's 10 ms steps on held, voiced sounds (causalvc.decoder.model.gate_hidden):
    #: smoother vowels ("ee" most), consonants untouched, no added delay. On by default for every voice (v4, v6, and
    #: from male and female inputs alike it measured smoother, with onsets and syllable movement kept); a switch-off.
    vowel_smoothing: bool = True
    #: Keep the voice going through vocal fry and creak, where the pitch tracker loses it (causalvc.fast, "Creak repair").
    creak_repair: bool = True
    #: How far back (seconds, per encoder layer) the content encoder's attention looks, CONTENT_LOOK_BACK_RANGE; the top is
    #: "full". Not in the apps: the shared encoder is trained to hear at 0.5 s what it hears with its whole window, and
    #: longer only lets long held notes drift noisy (ADR 0004, 0014). Kept settable (engine.json, set_setting) for tests.
    content_look_back: float = 0.5

    @property
    def input_gain(self):
        return db_to_linear(self.input_gain_db)

    @property
    def output_gain(self):
        return db_to_linear(self.output_gain_db)

    @property
    def monitor_gain(self):
        return db_to_linear(self.monitor_gain_db)

    def to_dict(self):
        return asdict(self)

    def global_dict(self):
        return {
            key: value
            for key, value in asdict(self).items()
            if key not in MODEL_SETTING_KEYS
        }

    def model_dict(self):
        return {key: getattr(self, key) for key in MODEL_SETTING_KEYS}


SETTING_TYPES = {field.name: field.type for field in fields(EngineSettings)}
# What each page's Reset button restores: the Performance page, and the Audio page's sound cleanup.
PERFORMANCE_DEFAULT_KEYS = (
    "block_time",
    "cuda_graphs",
)
CLEANUP_DEFAULT_KEYS = (
    "noise_gate_db",
    "input_denoise",
    "input_denoise_method",
    "hushwire_model",
    "soften_treble",
    "vowel_smoothing",
    "creak_repair",
)
#: Settings that used to be saved per voice and are now global (engine.json): until engine.json has one, the voice
#: in use at the first start after the change passes its saved value on.
FORMERLY_PER_VOICE_KEYS = ("input_gain_db", "vowel_smoothing")
#: engine.json's version, saved beside the settings. 2: the treble softener is off by default; a file without a version
#: (or an older one) holds the old default, not a choice, so its value is dropped once. What is picked after that stays.
#: 3: the content look-back left the apps, so a value saved from the old slider is dropped once (back to 0.5 s).
SETTINGS_VERSION = 3


def db_to_linear(db):
    return 10.0 ** (float(db) / 20.0)


class SettingError(ValueError):
    def __init__(self, key, message):
        super().__init__(message)
        self.key = key


def coerce_setting(key, value):
    """Validate one protocol value and convert it to the stored type."""
    if key not in SETTING_TYPES:
        raise SettingError(key, f"Unknown setting: {key}")
    kind = SETTING_TYPES[key]
    if kind is int:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
            raise SettingError(key, f"{key} must be a whole number")
        value = int(value)
        if key == "asio_buffer" and value not in ASIO_BUFFER_SIZES:
            raise SettingError(key, f"asio_buffer must be one of {', '.join(map(str, ASIO_BUFFER_SIZES))}")
        return value
    if kind is bool:
        if not isinstance(value, bool):
            raise SettingError(key, f"{key} must be true or false")
        return value
    if kind is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SettingError(key, f"{key} must be a number")
        value = float(value)
        if not math.isfinite(value):
            raise SettingError(key, f"{key} must be finite")
        if key in ("block_time",):
            value = max(0.01, value)
        if key == "formant_shift":
            value = min(max(value, -FORMANT_SHIFT_LIMIT), FORMANT_SHIFT_LIMIT)
        if key in ("input_gain_db", "output_gain_db", "monitor_gain_db"):
            value = min(max(value, -GAIN_DB_LIMIT), GAIN_DB_LIMIT)
        if key == "pitch":
            value = min(max(value, -PITCH_LIMIT), PITCH_LIMIT)
        if key == "pitch_offset_hz":
            value = min(max(value, -PITCH_OFFSET_LIMIT), PITCH_OFFSET_LIMIT)
        if key == "pitch_floor_hz":
            value = min(max(value, 0.0), PITCH_FLOOR_LIMIT)
        if key == "pitch_ceiling_hz":
            value = min(max(value, 0.0), PITCH_CEILING_LIMIT)
        if key == "pitch_baseline_hz":
            value = min(max(value, PITCH_BASELINE_RANGE[0]), PITCH_BASELINE_RANGE[1])
        if key in ("pitch_floor_keep", "pitch_ceiling_keep", "pitch_curve_strength", "index_rate"):
            value = min(max(value, 0.0), 1.0)
        if key == "file_input_volume":
            value = min(max(value, 0.0), 1.0)
        if key == "content_look_back":
            value = min(max(value, CONTENT_LOOK_BACK_RANGE[0]), CONTENT_LOOK_BACK_RANGE[1])
        return value
    if key == "pitch_curve_points":
        return sanitize_curve_points(value)
    if key == "monitor_device":
        if value is not None and not isinstance(value, str):
            raise SettingError(key, "monitor_device must be a string or null")
        return value or None
    if key == "monitor_hotkey":
        if not isinstance(value, str):
            raise SettingError(key, "monitor_hotkey must be a string")
        value = value.strip()
        if len(value) > MONITOR_HOTKEY_MAX_LENGTH:
            raise SettingError(key, f"monitor_hotkey must be at most {MONITOR_HOTKEY_MAX_LENGTH} characters")
        return value
    if not isinstance(value, str):
        raise SettingError(key, f"{key} must be a string")
    allowed = {
        "input_source": INPUT_SOURCES,
        "recording_mode": RECORDING_MODES,
        "loudness_target": LOUDNESS_TARGETS,
        "input_denoise_method": INPUT_DENOISE_METHODS,
        "hushwire_model": HUSHWIRE_MODELS,
        "pitch_curve_mode": PITCH_CURVE_MODES,
    }.get(key)
    if allowed and value not in allowed:
        raise SettingError(key, f"{key} must be one of {', '.join(allowed)}")
    return value


def load_settings(path=ENGINE_CONFIG_PATH):
    """Read engine.json; invalid or unknown entries fall back to defaults."""
    settings = EngineSettings()
    try:
        with open(path, "r", encoding="utf-8") as config_file:
            saved = json.load(config_file)
    except (OSError, ValueError):
        return settings
    if not isinstance(saved, dict):
        return settings
    version = saved.get("settings_version")
    if isinstance(version, bool) or not isinstance(version, int):
        version = 0
    if version < 2:
        saved.pop("soften_treble", None)
    if version < 3:
        saved.pop("content_look_back", None)
    for key, value in saved.items():
        if key in MODEL_SETTING_KEYS:
            continue
        try:
            setattr(settings, key, coerce_setting(key, value))
        except SettingError:
            continue
    return settings


def saved_setting_keys(path=ENGINE_CONFIG_PATH):
    """The keys engine.json holds (empty when it is missing or unreadable)."""
    try:
        with open(path, "r", encoding="utf-8") as config_file:
            saved = json.load(config_file)
    except (OSError, ValueError):
        return set()
    return set(saved) if isinstance(saved, dict) else set()


def save_settings(settings, path=ENGINE_CONFIG_PATH):
    write_json_atomic(path, {"settings_version": SETTINGS_VERSION, **settings.global_dict()})


def model_settings_from(saved):
    """One voice's settings (protocol keys) from what was saved for it (file keys), over the defaults."""
    defaults = EngineSettings()
    values = {key: getattr(defaults, key) for key in MODEL_SETTING_KEYS}
    if not isinstance(saved, dict):
        return values
    for key, file_key in MODEL_SETTING_FILE_KEYS.items():
        if file_key not in saved:
            continue
        try:
            values[key] = coerce_setting(key, saved[file_key])
        except SettingError:
            continue
    return values


def model_settings_to_save(values):
    """One voice's settings (protocol keys, or an EngineSettings) in their saved form (file keys)."""
    get = values.get if isinstance(values, dict) else lambda key: getattr(values, key)
    out = {}
    for key, file_key in MODEL_SETTING_FILE_KEYS.items():
        val = get(key)
        if isinstance(val, (bool, str, list)):
            out[file_key] = val
        else:
            out[file_key] = float(val)
    return out


def load_voice_settings(path=VOICE_SETTINGS_PATH):
    """Every voice's saved settings: {voice name: {file key: value}}."""
    try:
        with open(path, "r", encoding="utf-8") as settings_file:
            saved = json.load(settings_file)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        print(f"Could not read voice settings: {path}")
        return {}
    if not isinstance(saved, dict):
        return {}
    return {name: values for name, values in saved.items() if isinstance(name, str) and isinstance(values, dict)}


#: In a voice's entry: the checkpoint the user picked last, when it is not the newest one.
VOICE_CHECKPOINT_KEY = "checkpoint"


def has_model_settings(saved):
    """Whether a saved entry holds any per-voice setting (it may hold only the picked checkpoint)."""
    return isinstance(saved, dict) and any(file_key in saved for file_key in MODEL_SETTING_FILE_KEYS.values())


def migrate_voice_settings(store, groups, selected=""):
    """Give every voice with checkpoints (``tools.model_registry.VoiceGroup``) the settings that were
    saved per checkpoint, when it has none of its own: the selected checkpoint's (``selected``, the one
    in use last), else the newest checkpoint's that has any; a selected checkpoint that is not the
    newest also becomes the voice's picked one.  The checkpoint entries are kept.  Returns whether
    ``store`` changed."""
    changed = False
    for group in groups:
        names = [entry.name for entry in group.checkpoints]
        voice = store.get(group.name)
        if not has_model_settings(voice):
            candidates = [name for name in reversed(names) if name != group.name and has_model_settings(store.get(name))]
            if selected in candidates:
                candidates.insert(0, selected)
            if candidates:
                entry = dict(voice or {})
                entry.update({key: value for key, value in store[candidates[0]].items()
                              if key in MODEL_SETTING_FILE_KEYS.values()})
                if len(names) > 1 and selected in names and selected != group.latest.name:
                    entry.setdefault(VOICE_CHECKPOINT_KEY, selected)
                store[group.name] = entry
                changed = True
    return changed


def save_voice_settings(store, path=VOICE_SETTINGS_PATH):
    write_json_atomic(path, dict(sorted(store.items(), key=lambda item: item[0].casefold())))


def load_pitch_curves(path=PITCH_CURVES_PATH):
    """Saved custom pitch curve presets: {name: [[x_st, y_st], ...]}."""
    try:
        with open(path, "r", encoding="utf-8") as curves_file:
            saved = json.load(curves_file)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        print(f"Could not read pitch curves: {path}")
        return {}
    if not isinstance(saved, dict):
        return {}
    out = {}
    for name, points in saved.items():
        if not isinstance(name, str) or not name.strip():
            continue
        try:
            out[name.strip()[:64]] = sanitize_curve_points(points)
        except SettingError:
            continue
    return dict(sorted(out.items(), key=lambda item: item[0].casefold()))


def save_pitch_curves(curves, path=PITCH_CURVES_PATH):
    write_json_atomic(path, dict(sorted(curves.items(), key=lambda item: item[0].casefold())))


def write_json_atomic(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary_path = path + ".tmp"
    try:
        with open(temporary_path, "w", encoding="utf-8") as output:
            json.dump(data, output, ensure_ascii=False, indent=2)
        os.replace(temporary_path, path)
    except OSError:
        try:
            os.unlink(temporary_path)
        except OSError:
            pass
        raise
