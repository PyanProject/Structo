"""Translate Russian prompts with an optional, pre-provisioned local model."""
from functools import lru_cache
import os
from pathlib import Path
import re
import stat
from threading import Lock


CYRILLIC = re.compile(r"[\u0400-\u052f]")
_translation_lock = Lock()


class TranslationUnavailable(Exception):
    pass


@lru_cache(maxsize=1)
def load_model(directory):
    from ctranslate2 import Translator
    from sentencepiece import SentencePieceProcessor

    return (
        Translator(str(directory / "model"), device="cpu", inter_threads=1, intra_threads=2),
        SentencePieceProcessor(model_file=str(directory / "source.spm")),
        SentencePieceProcessor(model_file=str(directory / "target.spm")),
    )


def local_model_directory(value):
    directory = Path(value)
    if not directory.is_absolute() or directory.anchor.startswith(("\\\\", "//")):
        raise TranslationUnavailable
    directory = Path(os.path.abspath(directory))
    if os.name == "nt":
        from ctypes import c_wchar_p, windll

        # DRIVE_FIXED and DRIVE_RAMDISK. Mapped network drives also have a drive letter.
        if windll.kernel32.GetDriveTypeW(c_wchar_p(directory.anchor)) not in {3, 6}:
            raise TranslationUnavailable
    model = directory / "model"
    for path in (*reversed(directory.parents), directory, model):
        if not stat.S_ISDIR(reject_link(path).st_mode):
            raise TranslationUnavailable
    for path in (directory / "source.spm", directory / "target.spm", *model.iterdir()):
        if not stat.S_ISREG(reject_link(path).st_mode):
            raise TranslationUnavailable
    return directory


def reject_link(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise TranslationUnavailable
    return info


def translate_prompt(text, model_directory):
    if not CYRILLIC.search(text):
        return text
    if not model_directory:
        raise TranslationUnavailable
    # These runtimes load local files directly and have no model discovery or download step.
    try:
        directory = local_model_directory(model_directory)
        with _translation_lock:
            model, source, target = load_model(directory)
            tokens = source.encode(text, out_type=str)
            if not 0 < len(tokens) <= 1024:
                raise TranslationUnavailable
            (result,) = model.translate_batch(
                [tokens + ["</s>"]], beam_size=2, max_input_length=1025, max_decoding_length=512,
            )
            translated = target.decode(result.hypotheses[0]).strip()
    except (ImportError, OSError, RuntimeError, ValueError, IndexError) as error:
        raise TranslationUnavailable from error
    if not 1 <= len(translated) <= 500 or not translated.isprintable() or CYRILLIC.search(translated):
        raise TranslationUnavailable
    return translated
