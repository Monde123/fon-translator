from fastapi.testclient import TestClient

from fon_translator.api import create_app
from fon_translator.config import TranslatorConfig
from fon_translator.engine import FonTranslator
from fon_translator.tts import FonTTS, normalize_fon_tts_text


def test_normalize_fon_tts_text():
    assert normalize_fon_tts_text("  Mǐ ɖò «xwé»…  ") == "mǐ ɖò xwé..."
    assert normalize_fon_tts_text("Ɛɛn, Ɔ́") == "ɛɛn, ɔ́"


def test_tts_synthesis_and_api():
    tts = FonTTS()
    wav_bytes, sr, duration = tts.synthesize_wav("A fɔ́n ganjí à ?")
    assert sr == 22050
    assert duration > 0.2
    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"

    app = create_app(
        translator=FonTranslator(TranslatorConfig(beam_size=2)),
        tts=tts,
        preload=False,
    )
    client = TestClient(app)
    r = client.post("/api/tts", json={"text": "Kú dó zǎnzǎn."})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert r.content[:4] == b"RIFF"

    r_ogg = client.post("/api/tts", json={"text": "Kú dó zǎnzǎn.", "format": "ogg"})
    assert r_ogg.status_code == 200
    assert r_ogg.headers["content-type"] == "audio/ogg"
    assert r_ogg.content[:4] == b"OggS"
