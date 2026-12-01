import pytest

from fon_translator.config import resolve_language
from fon_translator.normalizer import (
    detect_language,
    normalize_text,
    split_paragraphs_and_sentences,
)


def test_resolve_language_aliases():
    assert resolve_language("fon") == "fon"
    assert resolve_language("Fongbe") == "fon"
    assert resolve_language("fon_Latn") == "fon"
    assert resolve_language("français") == "fr"
    assert resolve_language("English") == "en"
    with pytest.raises(ValueError):
        resolve_language("es")


def test_normalize_text_nfc_and_whitespace():
    # Decomposed 'ɔ́' (ɔ + U+0301) and redundant spaces
    raw = "  A   fɔ\u0301n   ganji\u0301   a\u0300 ? \r\n\r\n  Mi  kudo  "
    norm = normalize_text(raw)
    assert "   " not in norm
    assert "\r" not in norm
    assert norm == "A fɔ\u0301n ganjí à ?\n\nMi kudo"


def test_split_paragraphs_and_sentences():
    text = "Bonjour ! Comment ça va ?\nJe vais bien. Merci."
    chunks = split_paragraphs_and_sentences(text, max_chars=20)
    assert len(chunks) == 2
    assert chunks[0] == ["Bonjour !", "Comment ça va ?"]
    assert chunks[1] == ["Je vais bien.", "Merci."]


def test_detect_language():
    assert detect_language("A fɔ́n ganjí à ?") == "fon"
    assert detect_language("Un jló ná xɔ wɔ̌xúxú ɖo aximɛ.") == "fon"
    assert detect_language("Bonjour, comment allez-vous aujourd'hui ?") == "fr"
    assert detect_language("Hello, how are you today?") == "en"
