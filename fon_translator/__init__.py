"""Fon Translator — CPU-optimized Fon (Fongbe) <-> French <-> English translation."""

from fon_translator.config import LANGUAGES, MODEL_ID, TranslatorConfig
from fon_translator.engine import FonTranslator, TranslationResult

__all__ = [
    "FonTranslator",
    "LANGUAGES",
    "MODEL_ID",
    "TranslationResult",
    "TranslatorConfig",
]
__version__ = "0.1.0"
