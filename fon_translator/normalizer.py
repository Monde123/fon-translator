"""Text normalization, sentence segmentation, and lightweight language detection for Fon, French, and English."""

from __future__ import annotations

import re
import unicodedata

# Fon-specific letters and common tonal combinations
_FON_CHARS = set("ɔɛɖɲɣƆƐƉƝƔ")
_FR_CHARS = set("éèêëàâäîïôöùûüçœæÉÈÊËÀÂÄÎÏÔÖÙÛÜÇŒÆ")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
_MULTISPACE_RE = re.compile(r"[ \t]+")


def normalize_text(text: str) -> str:
    """Normalize Unicode to NFC and clean redundant horizontal whitespace."""
    if not text:
        return ""
    # NFC unifies base characters + combining tone marks where precomposed forms exist
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_MULTISPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    return "\n".join(lines).strip()


def split_paragraphs_and_sentences(text: str, max_chars: int = 280) -> list[list[str]]:
    """Split text into paragraphs, and each paragraph into sentence chunks <= max_chars."""
    normalized = normalize_text(text)
    if not normalized:
        return []

    paragraphs: list[list[str]] = []
    for para in normalized.split("\n"):
        para = para.strip()
        if not para:
            continue
        raw_sentences = _SENTENCE_SPLIT_RE.split(para)
        chunks: list[str] = []
        for sent in raw_sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) <= max_chars:
                chunks.append(sent)
            else:
                # Split overly long sentences on commas/semicolons or word boundaries
                words = sent.split(" ")
                buf = ""
                for w in words:
                    if buf and len(buf) + 1 + len(w) > max_chars:
                        chunks.append(buf)
                        buf = w
                    else:
                        buf = f"{buf} {w}".strip()
                if buf:
                    chunks.append(buf)
        if chunks:
            paragraphs.append(chunks)
    return paragraphs


def detect_language(text: str) -> str:
    """Lightweight heuristic language detector for ('fon', 'fr', 'en')."""
    if not text or not text.strip():
        return "fr"

    chars = set(text)
    if chars & _FON_CHARS:
        return "fon"

    # Check for combining tone marks often used in Fon (acute, grave, caron, tilde, breve)
    nfd = unicodedata.normalize("NFD", text)
    if any(unicodedata.category(c) == "Mn" and ord(c) in (0x0300, 0x0301, 0x0303, 0x0306, 0x030C) for c in nfd):
        # Distinguish French acute/grave on e/a/u from Fon tones on o/e/n/m
        lower = text.lower()
        if any(w in lower for w in ("ɛ", "ɔ", "ɖ", "gbɔn", "ganjí", "ɖò", "mǐ", "yě", "à ?")):
            return "fon"

    if chars & _FR_CHARS:
        return "fr"

    lower_words = set(re.findall(r"[a-zA-Z']+", text.lower()))
    fr_markers = {"le", "la", "les", "un", "une", "des", "je", "tu", "il", "nous", "vous", "est", "sont", "bonjour", "merci", "dans", "pour", "avec"}
    en_markers = {"the", "is", "are", "you", "we", "they", "hello", "thank", "with", "for", "and", "this", "that", "what", "how"}
    fon_markers = {"un", "mi", "ye", "do", "nu", "ganji", "a", "ka", "de", "gbon", "kpo", "wa", "yi", "xwe"}

    fr_score = len(lower_words & fr_markers)
    en_score = len(lower_words & en_markers)
    fon_score = len(lower_words & fon_markers)

    if en_score > fr_score and en_score >= fon_score:
        return "en"
    if fr_score >= en_score and fr_score >= fon_score and fr_score > 0:
        return "fr"
    if fon_score > fr_score and fon_score > en_score:
        return "fon"
    return "en" if en_score > 0 else "fr"
