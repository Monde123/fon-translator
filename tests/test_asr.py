from fon_translator.asr import FonASR, decode_audio_to_16k_mono
from fon_translator.tts import FonTTS


def test_decode_wav_and_ogg_and_asr():
    tts = FonTTS()
    ogg_bytes, _, _ = tts.synthesize_wav("A fɔ́n ganjí à ?", audio_format="ogg")
    assert ogg_bytes[:4] == b"OggS"

    pcm, dur = decode_audio_to_16k_mono(ogg_bytes)
    assert dur > 0.2
    assert len(pcm) > 3000

    asr = FonASR()
    fon_text, asr_dur, latency_ms = asr.transcribe_bytes(ogg_bytes)
    assert asr_dur > 0.2
    assert latency_ms > 0
    assert len(fon_text.strip()) > 0
