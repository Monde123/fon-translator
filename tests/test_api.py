from fastapi.testclient import TestClient

from fon_translator.api import create_app
from fon_translator.config import TranslatorConfig
from fon_translator.engine import FonTranslator

_engine = FonTranslator(TranslatorConfig(beam_size=2))
_app = create_app(translator=_engine, preload=False)
client = TestClient(_app)


def test_index_and_health_and_languages():
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Fon Translator" in r_index.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_langs = client.get("/api/languages")
    assert r_langs.status_code == 200
    assert set(r_langs.json()["languages"].keys()) == {"fon", "fr", "en"}


def test_translate_and_batch_endpoints():
    r = client.post(
        "/api/translate",
        json={"text": "Bonjour", "source_lang": "fr", "target_lang": "fon", "beam_size": 2},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["source_lang"] == "fr"
    assert body["target_lang"] == "fon"
    assert len(body["translated_text"]) > 0

    r_bad = client.post(
        "/api/translate",
        json={"text": "Bonjour", "source_lang": "xx", "target_lang": "fon"},
    )
    assert r_bad.status_code == 400

    r_batch = client.post(
        "/api/batch",
        json={"texts": ["Bonjour", "Merci"], "source_lang": "fr", "target_lang": "fon", "beam_size": 1},
    )
    assert r_batch.status_code == 200
    assert len(r_batch.json()["results"]) == 2


def test_cors_and_api_key_and_translate_and_speak():
    # CORS preflight / Origin header
    r_cors = client.get("/api/health", headers={"Origin": "https://example.com"})
    assert r_cors.status_code == 200
    assert r_cors.headers.get("access-control-allow-origin") == "*"

    # API key enforcement
    secured_app = create_app(translator=_engine, preload=False, api_key="secret-fon-key")
    secured_client = TestClient(secured_app)

    r_unauth = secured_client.post("/api/translate", json={"text": "Bonjour", "source_lang": "fr", "target_lang": "fon"})
    assert r_unauth.status_code == 401

    r_auth = secured_client.post(
        "/api/translate-and-speak",
        headers={"X-API-Key": "secret-fon-key"},
        json={"text": "Bonjour", "source_lang": "fr", "format": "ogg", "beam_size": 1},
    )
    assert r_auth.status_code == 200
    data = r_auth.json()
    assert len(data["fon_text"]) > 0
    assert data["format"] == "ogg"
    assert data["mime_type"] == "audio/ogg"
    assert len(data["audio_base64"]) > 100


def test_asr_endpoint():
    r_tts = client.post("/api/tts", json={"text": "A fɔ́n ganjí à ?", "format": "ogg"})
    assert r_tts.status_code == 200
    ogg_bytes = r_tts.content

    r_fr = client.post(
        "/api/asr",
        files={"file": ("voice.ogg", ogg_bytes, "audio/ogg")},
        data={"target_lang": "fr", "beam_size": "1"},
    )
    assert r_fr.status_code == 200
    body_fr = r_fr.json()
    assert len(body_fr["fon_text"].strip()) > 0
    assert len(body_fr["translated_text"].strip()) > 0
    assert body_fr["target_lang"] == "fr"
    assert body_fr["route"] == "direct"
    assert body_fr["duration_s"] > 0.2
    assert body_fr["asr_latency_ms"] > 0

    r_en = client.post(
        "/api/asr",
        files={"file": ("voice.ogg", ogg_bytes, "audio/ogg")},
        data={"target_lang": "en", "beam_size": "1", "strategy": "pivot"},
    )
    assert r_en.status_code == 200
    body_en = r_en.json()
    assert body_en["target_lang"] == "en"
    assert body_en["route"] == "pivot:fr"
    assert len(body_en["translated_text"].strip()) > 0

    r_bad_audio = client.post(
        "/api/asr",
        files={"file": ("bad.ogg", b"not-audio", "audio/ogg")},
        data={"target_lang": "fr"},
    )
    assert r_bad_audio.status_code == 400

    r_bad_lang = client.post(
        "/api/asr",
        files={"file": ("voice.ogg", ogg_bytes, "audio/ogg")},
        data={"target_lang": "xx"},
    )
    assert r_bad_lang.status_code == 400
