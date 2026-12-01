"""CPU-only Fon Text-to-Speech (TTS) engine using finanfa-tech/finanfa-fon-tts-v1 (Piper ONNX)."""

from __future__ import annotations

import io
import json
import re
import unicodedata
import wave
from pathlib import Path
from threading import Lock

import av
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

TTS_MODEL_ID = "finanfa-tech/finanfa-fon-tts-v1"
TTS_ONNX_FILE = "finanfa-fon-tts-v1.onnx"
TTS_JSON_FILE = "finanfa-fon-tts-v1.onnx.json"

_CHAR_FIX = {
    "ε": "ɛ",
    "Ɛ": "ɛ",
    "Ɔ": "ɔ",
    "Ɖ": "ɖ",
    "đ": "ɖ",
    "Đ": "ɖ",
    "’": "'",
    "‘": "'",
    "“": "",
    "”": "",
    "«": "",
    "»": "",
    '"': "",
    "…": "...",
    "\u00a0": " ",
    "ˊ": "\u0301",
    "ˋ": "\u0300",
    "ˇ": "\u030c",
}
_PAUSE_S = 0.35


def normalize_fon_tts_text(text: str) -> str:
    """Normalize Fon text to match finanfa-fon-tts-v1 vocabulary."""
    t = unicodedata.normalize("NFC", text)
    t = "".join(_CHAR_FIX.get(c, c) for c in t).lower()
    t = unicodedata.normalize("NFC", t)
    return re.sub(r"\s+", " ", t).strip()


def _float32_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Convert a 1D float32 numpy waveform (-1..1) into PCM16 WAV bytes."""
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _float32_to_encoded_bytes(audio: np.ndarray, sample_rate: int, audio_format: str) -> bytes:
    """Encode 1D float32 waveform into 'wav', 'ogg' (Opus for WhatsApp), or 'mp3'."""
    fmt = audio_format.strip().lower()
    if fmt == "wav":
        return _float32_to_wav_bytes(audio, sample_rate)

    if fmt not in ("ogg", "mp3"):
        raise ValueError(f"Format audio non supporté '{audio_format}'. Utilisez 'wav', 'ogg' ou 'mp3'.")

    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()

    codec = "libopus" if fmt == "ogg" else "libmp3lame"
    target_rate = 24000 if fmt == "ogg" else sample_rate

    with av.open(buf, mode="w", format=fmt) as container:
        stream = container.add_stream(codec, rate=target_rate)
        stream.layout = "mono"
        resampler = av.AudioResampler(format="s16", layout="mono", rate=target_rate)
        frame = av.AudioFrame.from_ndarray(pcm16.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = sample_rate
        for r_frame in resampler.resample(frame):
            for packet in stream.encode(r_frame):
                container.mux(packet)
        for r_frame in resampler.resample(None):
            for packet in stream.encode(r_frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)

    return buf.getvalue()


class FonTTS:
    """Lazy-loaded, thread-safe ONNX Runtime TTS engine for Fon."""

    def __init__(self, model_id: str = TTS_MODEL_ID, intra_threads: int = 2) -> None:
        self.model_id = model_id
        self.intra_threads = intra_threads
        self._lock = Lock()
        self._sess: ort.InferenceSession | None = None
        self._cfg: dict | None = None
        self._idmap: dict[str, list[int]] = {}
        self._sample_rate: int = 22050
        self._inf: dict = {}

    @property
    def is_loaded(self) -> bool:
        return self._sess is not None

    def load(self) -> None:
        """Download (if needed) and load the 63.5 MB Piper ONNX model into CPU RAM."""
        if self.is_loaded:
            return
        with self._lock:
            if self.is_loaded:
                return
            onnx_path = hf_hub_download(self.model_id, filename=TTS_ONNX_FILE)
            json_path = hf_hub_download(self.model_id, filename=TTS_JSON_FILE)

            cfg = json.loads(Path(json_path).read_text(encoding="utf-8"))
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.intra_threads
            opts.inter_op_num_threads = 1

            self._sess = ort.InferenceSession(
                onnx_path,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._cfg = cfg
            self._idmap = cfg["phoneme_id_map"]
            self._sample_rate = int(cfg["audio"]["sample_rate"])
            self._inf = cfg.get("inference", {})

    def _text_to_ids(self, text: str) -> list[int]:
        m = self._idmap
        ids = list(m["^"]) + list(m["_"])
        for ch in unicodedata.normalize("NFD", text):
            if ch not in m:
                continue
            ids += m[ch] + m["_"]
        return ids + list(m["$"])

    def _synth_line(self, line: str, length_scale: float) -> np.ndarray:
        assert self._sess is not None and self._cfg is not None
        ids = self._text_to_ids(line)
        feeds = {
            "input": np.array([ids], dtype=np.int64),
            "input_lengths": np.array([len(ids)], dtype=np.int64),
            "scales": np.array(
                [
                    float(self._inf.get("noise_scale", 0.667)),
                    float(length_scale),
                    float(self._inf.get("noise_w", 0.8)),
                ],
                dtype=np.float32,
            ),
        }
        if self._cfg.get("num_speakers", 1) > 1:
            feeds["sid"] = np.array([0], dtype=np.int64)
        return self._sess.run(None, feeds)[0].squeeze()

    def synthesize_wav(
        self,
        text: str,
        length_scale: float = 1.0,
        audio_format: str = "wav",
    ) -> tuple[bytes, int, float]:
        """Synthesize Fon text to WAV, OGG (Opus), or MP3 bytes. Returns (bytes, sample_rate, duration_s)."""
        self.load()
        lines = [normalize_fon_tts_text(line) for line in re.split(r"[\r\n]+", text)]
        lines = [line for line in lines if line]
        if not lines:
            raise ValueError("Texte vide pour la synthèse vocale.")

        pause = np.zeros(int(_PAUSE_S * self._sample_rate), dtype=np.float32)
        parts: list[np.ndarray] = []
        with self._lock:
            for idx, line in enumerate(lines):
                if idx:
                    parts.append(pause)
                parts.append(self._synth_line(line, length_scale))

        waveform = np.concatenate(parts)
        duration_s = float(len(waveform) / self._sample_rate)
        encoded = _float32_to_encoded_bytes(waveform, self._sample_rate, audio_format)
        return encoded, self._sample_rate, duration_s
