"""A .cvc may come from anyone: one that carries code, or more than a voice holds, is refused and runs nothing.

A .cvc's networks are torch checkpoints, which are pickles: loaded carelessly, a pickle can call any function.
Every load here uses torch's weights-only mode, which builds tensors and plain values and refuses the rest, and
an import also checks that each network holds what a voice's does (voice_files.check_cvc).
"""

import ast
import io
import json
import os
import pickle
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import torch

from engine.settings import GAIN_DB_LIMIT, PITCH_LIMIT, coerce_setting, model_settings_from
from tests.test_model_import import decoder_bytes
from tools.model_import import ModelImportError, import_models, voice_files
from tools.model_registry import discover_models

REPOSITORY = Path(__file__).resolve().parents[2]
#: The code that ships or reads voices; tests save and load their own files.
CHECKED = ("causalvc", "realtime", "training", "vcbench", "scripts")


class _Trap:
    """Pickles as a call to os.mkdir(marker): anything that runs a voice file's code makes the marker appear."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (os.mkdir, (self.marker,))


def trapped(marker, **content) -> bytes:
    buffer = io.BytesIO()
    torch.save({**content, "trap": _Trap(marker)}, buffer)
    return buffer.getvalue()


def weights_bytes(content) -> bytes:
    buffer = io.BytesIO()
    torch.save(content, buffer)
    return buffer.getvalue()


def own_network():
    return {"cfg": {}, "model": {"weight": torch.zeros(2)}}


class HostileVoiceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.models = self.root / "models"
        self.marker = self.root / "code-ran"

    def voice(self, name="Alto.cvc", decoder=None, members=None, meta=None):
        """A .cvc with `members` (name -> bytes) beside its voice.json and decoder."""
        path = self.root / name
        description = {"format": "causalvc-voice", "version": 1, "name": Path(name).stem, "decoder": "decoder.pt",
                       "speaker": "Alto", **(meta or {})}
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("voice.json", json.dumps(description))
            archive.writestr("decoder.pt", decoder_bytes("Alto") if decoder is None else decoder)
            for member, data in (members or {}).items():
                archive.writestr(member, data)
        return path

    def assert_refused(self, path):
        with self.assertRaises(ModelImportError) as raised:
            import_models([str(path)], self.models)
        self.assertEqual(raised.exception.code, "import_failed")
        self.assertFalse(self.marker.exists(), "the voice file's code ran")
        self.assertEqual(list(self.models.rglob("*.cvc")), [])
        return raised.exception.message

    def test_the_trap_is_live(self):
        """What the other tests drop really does run code when loaded the careless way."""
        torch.load(io.BytesIO(trapped(self.marker, speakers=["Alto"])), weights_only=False)
        self.assertTrue(self.marker.exists())

    def test_a_voice_carrying_code_is_refused_and_runs_nothing(self):
        decoder = {"generator": {"speaker.weight": torch.zeros(1, 4)}, "cfg": {}, "speakers": ["Alto"]}
        cases = {
            "decoder.pt": dict(decoder=trapped(self.marker, **decoder)),
            "index.pt": dict(members={"index.pt": trapped(self.marker, frames=torch.zeros(3, 4))}),
            "encoder.pt": dict(members={"encoder.pt": trapped(self.marker, **own_network())}, meta={"encoder": "encoder.pt"}),
            "pitch.pt": dict(members={"pitch.pt": trapped(self.marker, **own_network())}, meta={"pitch": "pitch.pt"}),
        }
        for member, parts in cases.items():
            # Even with the variable that turns torch's weights-only default off (some older guides say to set it).
            for env in ({}, {"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}):
                with self.subTest(member=member, env=env), mock.patch.dict(os.environ, env):
                    message = self.assert_refused(self.voice(**parts))
                    self.assertIn(member, message)
                    self.assertIn("other than network weights", message)

    def test_loading_a_voice_put_in_by_hand_runs_nothing(self):
        """A file copied into the models folder skips the import check; loading it still runs none of its code."""
        from causalvc.fast import FastStreamingVC

        decoder = {"generator": {"speaker.weight": torch.zeros(1, 4)}, "cfg": {}, "speakers": ["Alto"]}
        path = self.voice(decoder=trapped(self.marker, **decoder))
        with mock.patch.dict(os.environ, {"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}):
            with self.assertRaises(pickle.UnpicklingError):
                FastStreamingVC(f"{path}!/decoder.pt", pitch="unused", device="cpu")
        self.assertFalse(self.marker.exists())

    def test_networks_that_are_not_a_voices_are_refused(self):
        cases = {
            "junk": dict(decoder=b"not a checkpoint"),
            "no generator": dict(decoder=weights_bytes({"cfg": {}, "speakers": ["Alto"]})),
            "generator of non-tensors": dict(decoder=weights_bytes({"generator": {"w": 1}, "cfg": {}, "speakers": ["Alto"]})),
            "another speaker": dict(decoder=decoder_bytes("Bass")),
            "index without frames": dict(members={"index.pt": weights_bytes({"rows": torch.zeros(3, 4)})}),
            "flat index": dict(members={"index.pt": weights_bytes({"frames": torch.zeros(3)})}),
            "encoder of junk": dict(members={"encoder.pt": b"encoder"}),
            "encoder without weights": dict(members={"encoder.pt": weights_bytes({"cfg": {}})}),
        }
        for case, parts in cases.items():
            with self.subTest(case=case):
                self.assert_refused(self.voice(**parts))

    def test_a_voice_with_its_own_networks_and_index_is_added(self):
        path = self.voice(members={"encoder.pt": weights_bytes(own_network()), "pitch.pt": weights_bytes(own_network()),
                                   "index.pt": weights_bytes({"frames": torch.zeros(3, 4, dtype=torch.float16)})},
                          meta={"encoder": "encoder.pt", "pitch": "pitch.pt"})
        self.assertEqual(import_models([str(path)], self.models), ["Alto"])
        self.assertTrue((self.models / "Alto" / "Alto.cvc").is_file())

    def test_oversized_text_is_refused_before_it_is_read(self):
        path = self.root / "Big.cvc"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:  # 2 MB of spaces is a tiny zip
            archive.writestr("voice.json", '{"format": "causalvc-voice", "speaker": "Alto"}' + " " * (2 << 20))
            archive.writestr("decoder.pt", decoder_bytes("Alto"))
        self.assertIn("too large", self.assert_refused(path))
        path = self.voice("Loud.cvc", members={"realtime_settings.json": " " * (2 << 20)})
        self.assertIn("too large", self.assert_refused(path))

    def test_an_older_voice_folder_carrying_code_is_refused_and_leaves_nothing(self):
        """The older format (a description beside its decoder.pt) is packed into a .cvc on import, which opens its
        decoder first: that too refuses code with a plain reason, and leaves no folder behind."""
        folder = self.root / "drop" / "Older"
        folder.mkdir(parents=True)
        decoder = {"generator": {"speaker.weight": torch.zeros(1, 4)}, "cfg": {}, "speakers": ["Alto"]}
        (folder / "decoder.pt").write_bytes(trapped(self.marker, **decoder))
        (folder / "Older.causalvc.json").write_text(json.dumps({"decoder": "decoder.pt", "speaker": "Alto"}))
        with mock.patch.dict(os.environ, {"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}):
            message = self.assert_refused(folder / "Older.causalvc.json")
        self.assertIn("other than network weights", message)
        self.assertNotIn("weights_only", message)  # not torch's advice to load it the careless way
        self.assertEqual(list(self.models.iterdir()), [])

    def test_a_network_packed_far_smaller_than_it_unpacks_is_refused_unread(self):
        """A few kB that would unpack to tens of MB (or GB): no voice's network compresses like that."""
        path = self.root / "Bomb.cvc"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("voice.json", json.dumps({"format": "causalvc-voice", "version": 1, "speaker": "Alto"}))
            archive.writestr("decoder.pt", bytes(24 << 20), zipfile.ZIP_DEFLATED)
        self.assertLess(path.stat().st_size, 1 << 20)
        self.assertIn("unpacks to far more", self.assert_refused(path))  # refused from its sizes, before it is read

    def test_a_voice_folder_linked_elsewhere_still_takes_imports(self):
        elsewhere = self.root / "other-drive" / "Kira"
        elsewhere.mkdir(parents=True)
        self.models.mkdir()
        try:
            (self.models / "Kira").symlink_to(elsewhere, target_is_directory=True)
        except OSError:
            self.skipTest("this system can't make links")
        path = self.voice("Kira-2000s.cvc")
        self.assertEqual(import_models([str(path)], self.models), ["Kira-2000s"])
        self.assertTrue((elsewhere / "Kira-2000s.cvc").is_file())

    def test_names_cannot_leave_the_models_folder(self):
        for dropped, added in (("...cvc", "Voice"), (".hidden.cvc", "hidden"), ("..-100s.cvc", "-100s"),
                               (" . .cvc", "Voice")):
            with self.subTest(dropped=dropped):
                with tempfile.TemporaryDirectory() as temp:
                    models = Path(temp) / "app" / "models"
                    source = Path(temp) / "drop"
                    source.mkdir()
                    path = source / dropped
                    path.write_bytes(self.voice().read_bytes())
                    self.assertEqual(import_models([str(path)], models), [added])
                    (placed,) = (Path(temp) / "app").rglob("*.cvc")
                    self.assertIn(models.resolve(), placed.resolve().parents)
                    self.assertEqual([entry.name for entry in discover_models(models)], [added])

    def test_a_folder_name_that_would_escape_is_refused(self):
        """Should a name ever spell a path out of the folder, the import refuses it rather than write there."""
        with mock.patch("tools.model_import.voice_folder_name", return_value="/elsewhere"):
            message = self.assert_refused(self.voice())
        self.assertIn("can't be used", message)


class CarriedSettingsTest(unittest.TestCase):
    def test_a_voices_gains_and_pitch_stay_within_the_sliders(self):
        values = model_settings_from({"output_gain_db": 200.0, "monitor_gain_db": -500.0, "pitch": 1000.0})
        self.assertEqual(values["output_gain_db"], GAIN_DB_LIMIT)
        self.assertEqual(values["monitor_gain_db"], -GAIN_DB_LIMIT)
        self.assertEqual(values["pitch"], PITCH_LIMIT)
        self.assertEqual(coerce_setting("input_gain_db", 99.0), GAIN_DB_LIMIT)
        self.assertEqual(coerce_setting("output_gain_db", -6.5), -6.5)


class EveryLoadIsWeightsOnlyTest(unittest.TestCase):
    def test_every_torch_load_asks_for_weights_only(self):
        """Not left to torch's default, which TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD can turn off."""
        careless = []
        for folder in CHECKED:
            for path in sorted((REPOSITORY / folder).rglob("*.py")):
                if "tests" in path.relative_to(REPOSITORY).parts or ".venv" in path.parts:
                    continue
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
                    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "load"
                            and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"):
                        weights_only = next((k.value for k in node.keywords if k.arg == "weights_only"), None)
                        if not (isinstance(weights_only, ast.Constant) and weights_only.value is True):
                            careless.append(f"{path.relative_to(REPOSITORY)}:{node.lineno}")
        self.assertEqual(careless, [])


if __name__ == "__main__":
    unittest.main()
