import pytest

from fon_translator.config import TranslatorConfig
from fon_translator.engine import FonTranslator


@pytest.fixture(scope="module")
def translator() -> FonTranslator:
    engine = FonTranslator(TranslatorConfig(beam_size=2, cache_size=64))
    engine.load()
    return engine


def test_fr_to_fon_and_cache(translator: FonTranslator):
    res1 = translator.translate("Le ministre est venu ici.", source_lang="fr", target_lang="fon")
    assert res1.source_lang == "fr"
    assert res1.target_lang == "fon"
    assert res1.route == "direct"
    assert res1.cached is False
    assert len(res1.translated_text) > 3

    res2 = translator.translate("Le ministre est venu ici.", source_lang="fr", target_lang="fon")
    assert res2.cached is True
    assert res2.translated_text == res1.translated_text


def test_fon_to_fr(translator: FonTranslator):
    res = translator.translate("A fɔ́n ganjí à ?", source_lang="fon", target_lang="fr")
    assert res.route == "direct"
    assert any(w in res.translated_text.lower() for w in ("réveillé", "bien", "comment"))


def test_en_to_fon_pivot_and_direct(translator: FonTranslator):
    pivot = translator.translate(
        "Hello, how are you today?", source_lang="en", target_lang="fon", strategy="pivot"
    )
    assert pivot.route == "pivot:fr"
    assert len(pivot.translated_text) > 3

    direct = translator.translate(
        "I want to buy bread at the market.", source_lang="en", target_lang="fon", strategy="direct"
    )
    assert direct.route == "direct"
    assert len(direct.translated_text) > 3


def test_fon_to_en_and_fr_en(translator: FonTranslator):
    res_fon_en = translator.translate("yě jɛ kpo", source_lang="fon", target_lang="en", strategy="pivot")
    assert res_fon_en.route == "pivot:fr"
    assert len(res_fon_en.translated_text) > 3

    res_en_fr = translator.translate("Good morning.", source_lang="en", target_lang="fr")
    assert "bonjour" in res_en_fr.translated_text.lower()


def test_identity_and_empty(translator: FonTranslator):
    empty = translator.translate("   ", source_lang="fr", target_lang="fon")
    assert empty.translated_text == ""
    assert empty.route == "noop"

    same = translator.translate("Bonjour", source_lang="fr", target_lang="fr")
    assert same.translated_text == "Bonjour"
    assert same.route == "identity"


def test_memory_footprint_under_limit(translator: FonTranslator):
    stats = translator.stats()
    assert stats["loaded"] is True
    # Must stay lightweight for 8 GB RAM PCs (< 1.8 GB RSS)
    assert stats["rss_mb"] < 1800
