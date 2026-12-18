"""Add dropped voices to the models folder.

A .cvc voice file (see causalvc/voice.py) is copied in as it is, into its
voice's folder: Kira-3000s.cvc goes to models/Kira/.  An older voice
description (.causalvc.json) is packed into a .cvc there.  Each voice is
named after its file.

A voice may come from anyone, so it is checked first (voice_files.check_cvc):
every network inside must open as plain weights and hold what a voice's does,
or the file is refused and nothing is added.
"""

import os
import pickle
import re
import shutil
import sys
import uuid
from pathlib import Path

from tools.model_registry import PROJECT_ROOT, VOICE_SUFFIXES, discover_models, remove_if_empty, voice_folder_name

if str(PROJECT_ROOT) not in sys.path:  # the causalvc package, when it is not installed in this environment
    sys.path.insert(0, str(PROJECT_ROOT))

from causalvc import voice as voice_files  # noqa: E402

CVC_SUFFIX = voice_files.CVC_SUFFIX
NO_VOICE_MESSAGE = "Drop a voice's .cvc file (written when a voice is built)."


class ModelImportError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def voice_name(path):
    """The voice's name: the file name without its .cvc or .causalvc.json ending, or None
    for a file that is not a voice."""
    name = Path(path).name
    for suffix in (CVC_SUFFIX, *VOICE_SUFFIXES):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return None


def clean_name(name):
    """`name` without leading or trailing dots and spaces: ".." would climb out of the voices folder, a leading dot
    hides a voice, and Windows drops trailing ones."""
    return re.sub(r"^[\s.]+|[\s.]+$", "", name)


def plan_import(paths):
    """The voice files among the dropped paths."""
    files = [Path(path) for path in paths]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise ModelImportError("import_failed", f"File not found: {missing[0]}")
    voices = [path for path in files if voice_name(path) is not None]
    if not voices:
        raise ModelImportError("import_no_model_file", NO_VOICE_MESSAGE)
    return voices


def unique_name(models_root, name):
    """``name``, or ``name (2)`` and so on, so it clashes with no voice there (in any of its
    folders) and no file or folder at its top."""
    root = Path(models_root)
    taken = {entry.name.casefold() for entry in discover_models(root)}
    if root.is_dir():
        taken |= {path.name.casefold() for path in root.iterdir()}
    candidate = name
    number = 2
    while candidate.casefold() in taken or f"{candidate}{CVC_SUFFIX}".casefold() in taken:
        candidate = f"{name} ({number})"
        number += 1
    return candidate


def import_models(paths, models_root):
    """Add the dropped voices and return their names.

    Each is written under a hidden name and renamed into place only when
    complete, so an interrupted copy never shows up as a half-added voice.
    """
    voices = plan_import(paths)
    os.makedirs(models_root, exist_ok=True)
    # Compared as written, not through links: a voice folder linked to another drive is still inside.
    root = Path(os.path.abspath(models_root))
    names = []
    for voice in voices:
        base = clean_name(voice_name(voice)) or "Voice"
        name = unique_name(models_root, base)
        folder = voice_files.voice_folder(models_root, clean_name(voice_folder_name(base)) or base)
        target = folder / f"{name}{CVC_SUFFIX}"
        staging = folder / f".import-{uuid.uuid4().hex}{CVC_SUFFIX}"
        if root not in Path(os.path.abspath(target)).parents:  # nothing a name can spell may put a voice outside the models folder
            raise ModelImportError("import_failed", f"{Path(voice).name}: that name can't be used for a voice")
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if voice_files.is_cvc(voice):
                voice_files.check_cvc(voice)  # refuse a file that is not a voice, or holds more than weights
                shutil.copyfile(voice, staging)
            else:
                try:
                    voice_files.folder_to_cvc(voice, staging, settings=True, name=name)
                except (pickle.UnpicklingError, RuntimeError, EOFError) as error:  # torch refusing what it was given
                    raise voice_files.VoiceFileError(f"{Path(voice).name}: its networks hold something other than "
                                                     f"network weights, so they were not loaded ({type(error).__name__})"
                                                     ) from error
                voice_files.check_cvc(staging, Path(voice).name)  # what the older description named, packed: checked too
            os.replace(staging, target)
        except (OSError, ValueError, KeyError) as error:  # VoiceFileError is a ValueError
            staging.unlink(missing_ok=True)
            remove_if_empty(folder, models_root)
            raise ModelImportError("import_failed", str(error)) from error
        names.append(name)
    return names
