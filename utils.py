"""Shared utilities for the Meeting Assistant pipeline.

Consolidates duplicated patterns found across core_pipeline, nlp_pipeline,
speech_emotion, and app modules.
"""

import json
import logging
import os
import warnings
from typing import Optional

import torch
from loguru import logger
from transformers import logging as transformers_logging


# ---------------------------------------------------------------------------
# Logging / warnings suppression
# ---------------------------------------------------------------------------

def suppress_transformers_logging():
    """Silence noisy transformers warnings (duplicated in 3+ modules)."""
    transformers_logging.set_verbosity_error()
    logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Device resolution helpers
# ---------------------------------------------------------------------------

def resolve_pipeline_device(device: str = "auto") -> int:
    """Convert a device specifier to a HuggingFace *pipeline* device int.

    Returns 0 for CUDA, -1 for CPU.  Accepts ``"auto"``, ``"cpu"``,
    ``"cuda"``, ``"cuda:0"``, an integer, or a ``torch.device``.
    """
    if device == "auto":
        return 0 if torch.cuda.is_available() else -1
    if isinstance(device, int):
        return device
    if isinstance(device, str):
        if device.startswith("cuda"):
            return 0
        if device == "cpu":
            return -1
        return -1
    # torch.device or similar
    if hasattr(device, "type"):
        return 0 if device.type == "cuda" else -1
    return -1


def resolve_torch_device(device: str = "auto") -> torch.device:
    """Convert a device specifier to a ``torch.device``.

    Accepts ``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:0"``, or an int
    (0 → cuda, -1 → cpu).
    """
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, int):
        return torch.device("cuda" if device >= 0 else "cpu")
    return torch.device(device)


def resolve_device_string(device: str = "auto") -> str:
    """Convert ``"auto"`` to ``"cuda"`` or ``"cpu"``."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


# ---------------------------------------------------------------------------
# HuggingFace pipeline score normalisation
# ---------------------------------------------------------------------------

def normalize_scores_list(raw) -> list[dict]:
    """Normalise the heterogeneous output of HF ``pipeline(top_k=None)``.

    Handles single-dict, flat list-of-dicts, or batched (list-of-lists)
    return shapes and always returns a flat ``list[dict]``.
    """
    if isinstance(raw, dict):
        return [raw]
    if raw and isinstance(raw[0], dict):
        return raw
    if raw and isinstance(raw[0], list):
        return raw[0]
    return raw


# ---------------------------------------------------------------------------
# Emotion emoji mapping (canonical, used by nlp_pipeline & app)
# ---------------------------------------------------------------------------

EMOTION_EMOJI: dict[str, str] = {
    "joy": "😊",
    "happy": "😊",
    "neutral": "😐",
    "anger": "😠",
    "angry": "😠",
    "disgust": "🤢",
    "fear": "😨",
    "fearful": "😨",
    "sadness": "😢",
    "sad": "😢",
    "surprise": "😲",
    "surprised": "😲",
}


# ---------------------------------------------------------------------------
# Language-name lookup (subset used in UI + full Whisper table)
# ---------------------------------------------------------------------------

LANGUAGE_NAMES: dict[str, str] = {
    "en": "English", "zh": "Chinese", "fr": "French", "de": "German",
    "es": "Spanish", "ja": "Japanese", "ar": "Arabic", "hi": "Hindi",
    "pt": "Portuguese", "ru": "Russian", "pl": "Polish", "ko": "Korean",
    "tr": "Turkish", "nl": "Dutch", "sv": "Swedish", "it": "Italian",
    "id": "Indonesian", "fi": "Finnish", "vi": "Vietnamese",
    "he": "Hebrew", "uk": "Ukrainian", "el": "Greek", "ms": "Malay",
    "cs": "Czech", "ro": "Romanian", "da": "Danish", "hu": "Hungarian",
    "ta": "Tamil", "no": "Norwegian", "th": "Thai", "ur": "Urdu",
    "hr": "Croatian", "bg": "Bulgarian", "lt": "Lithuanian", "la": "Latin",
    "mi": "Maori", "ml": "Malayalam", "cy": "Welsh", "sk": "Slovak",
    "te": "Telugu", "fa": "Persian", "lv": "Latvian", "bn": "Bengali",
    "sr": "Serbian", "az": "Azerbaijani", "sl": "Slovenian", "kn": "Kannada",
    "et": "Estonian", "mk": "Macedonian", "br": "Breton", "eu": "Basque",
    "is": "Icelandic", "hy": "Armenian", "ne": "Nepali", "mn": "Mongolian",
    "bs": "Bosnian", "kk": "Kazakh", "sq": "Albanian", "sw": "Swahili",
    "gl": "Galician", "mr": "Marathi", "pa": "Punjabi", "si": "Sinhala",
    "km": "Khmer", "sn": "Shona", "yo": "Yoruba", "so": "Somali",
    "af": "Afrikaans", "oc": "Occitan", "ka": "Georgian", "be": "Belarusian",
    "tg": "Tajik", "sd": "Sindhi", "gu": "Gujarati", "am": "Amharic",
    "yi": "Yiddish", "lo": "Lao", "uz": "Uzbek", "fo": "Faroese",
    "ht": "Haitian Creole", "ps": "Pashto", "tk": "Turkmen", "nn": "Nynorsk",
    "mt": "Maltese", "sa": "Sanskrit", "lb": "Luxembourgish", "my": "Myanmar",
    "bo": "Tibetan", "tl": "Tagalog", "mg": "Malagasy", "as": "Assamese",
    "tt": "Tatar", "haw": "Hawaiian", "ln": "Lingala", "ha": "Hausa",
    "ba": "Bashkir", "jw": "Javanese", "su": "Sundanese",
    "ca": "Catalan",
}


def get_language_name(code: str) -> str:
    """Return a human-readable language name for *code*, falling back to
    the uppercased code itself."""
    return LANGUAGE_NAMES.get(code.lower(), code.upper())


# ---------------------------------------------------------------------------
# JSON save helper
# ---------------------------------------------------------------------------

def save_json(data: dict, path: str, label: str = "Data"):
    """Write *data* as indented JSON to *path* and log the action."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info(f"{label} saved: {path}")


# ---------------------------------------------------------------------------
# LoRA adapter loading helper
# ---------------------------------------------------------------------------

def load_lora_adapter(model, adapter_dir: str):
    """Wrap *model* with a LoRA adapter if *adapter_dir* exists on disk.

    Returns the (possibly wrapped) model.
    """
    if os.path.exists(adapter_dir):
        from peft import PeftModel
        logger.info(f"Loading fine-tuned LoRA adapter from {adapter_dir}...")
        model = PeftModel.from_pretrained(model, adapter_dir)
    return model
