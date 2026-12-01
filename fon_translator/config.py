"""Configuration and language mappings for Fon Translator."""

from __future__ import annotations

import os
from dataclasses import dataclass

MODEL_ID = "finanfa-tech/nllb-fr-fon-v1"

# Friendly codes -> NLLB-200 BCP-47/script tags
LANGUAGES: dict[str, dict[str, str]] = {
    "fon": {
        "nllb": "fon_Latn",
        "name": "Fongbe (Fon)",
        "native_name": "Fɔngbè",
    },
    "fr": {
        "nllb": "fra_Latn",
        "name": "French",
        "native_name": "Français",
    },
    "en": {
        "nllb": "eng_Latn",
        "name": "English",
        "native_name": "English",
    },
}

LANGUAGE_ALIASES: dict[str, str] = {
    "fon": "fon",
    "fongbe": "fon",
    "fon_latn": "fon",
    "fr": "fr",
    "fra": "fr",
    "french": "fr",
    "français": "fr",
    "francais": "fr",
    "fra_latn": "fr",
    "en": "en",
    "eng": "en",
    "english": "en",
    "anglais": "en",
    "eng_latn": "en",
}


def resolve_language(code: str) -> str:
    """Resolve a user-supplied language code or name to canonical ('fon', 'fr', 'en')."""
    normalized = code.strip().lower()
    if normalized in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[normalized]
    supported = ", ".join(sorted(LANGUAGES.keys()))
    raise ValueError(f"Unsupported language '{code}'. Supported: {supported}")


def default_intra_threads() -> int:
    """Pick a CPU-friendly thread count (half of logical cores, capped at 4 for low RAM/heat)."""
    cores = os.cpu_count() or 4
    return max(1, min(4, cores // 2 if cores >= 4 else cores))


@dataclass(slots=True)
class TranslatorConfig:
    """Runtime configuration tuned for CPU-only, 8 GB RAM machines."""

    model_id: str = MODEL_ID
    model_path: str | None = None
    device: str = "cpu"
    compute_type: str = "int8_float32"
    intra_threads: int = default_intra_threads()
    inter_threads: int = 1
    beam_size: int = 4
    max_decoding_length: int = 128
    en_fon_strategy: str = "pivot"  # "pivot" (via French, higher quality) or "direct" (faster)
    cache_size: int = 512
