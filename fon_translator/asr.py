"""CPU-only Fon Speech-to-Text (ASR) using Inebranlable/mms-300m-fongbe-onnx and PyAV."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from threading import Lock

import av
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

from fon_translator.normalizer import normalize_text

ASR_MODEL_ID = "Inebranlable/mms-300m-fongbe-onnx"
ASR_ONNX_FILE = "onnx/model_quantized.onnx"
ASR_CONFIG_FILE = "config.json"
ASR_VOCAB_FILE = "vocab.json"
TARGET_SAMPLE_RATE = 16000


def decode_audio_to_16k_mono(audio_bytes: bytes) -> tuple[np.ndarray, float]:
    """Decode WAV, OGG/Opus (WhatsApp), MP3, M4A, or WebM bytes into 16 kHz mono float32 PCM."""
    if not audio_bytes:
        raise ValueError("Fichier audio vide.")

    resampler = av.AudioResampler(format="flt", layout="mono", rate=TARGET_SAMPLE_RATE)
    chunks: list[np.ndarray] = []

    try:
        with av.open(io.BytesIO(audio_bytes)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise ValueError("Aucune piste audio trouvée dans le fichier.")
            stream = audio_streams[0]
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    chunks.append(arr.reshape(-1))
            # Flush resampler
            for resampled in resampler.resample(None):
                chunks.append(resampled.to_ndarray().reshape(-1))
    except av.FFmpegError as exc:
        raise ValueError(f"Format audio invalide ou fichier corrompu : {exc}") from exc

    if not chunks:
        raise ValueError("Impossible d'extraire des échantillons audio.")

    waveform = np.concatenate(chunks).astype(np.float32)
    duration_s = float(len(waveform) / TARGET_SAMPLE_RATE)
    return waveform, duration_s


def _ctc_greedy_decode(
    logits: np.ndarray,
    id_to_token: dict[int, str],
    pad_token_id: int,
    unk_token_id: int | None = None,
) -> str:
    """Collapse repeated CTC token IDs and remove blanks/padding."""
    pred_ids = np.argmax(logits, axis=-1).tolist()
    prev_id = None
    chars: list[str] = []
    for idx in pred_ids:
        if idx == prev_id:
            continue
        prev_id = idx
        if idx == pad_token_id or (unk_token_id is not None and idx == unk_token_id):
            continue
        tok = id_to_token.get(idx, "")
        if tok == "|":
            chars.append(" ")
        elif tok and not (tok.startswith("[") and tok.endswith("]")):
            chars.append(tok)
    return normalize_text("".join(chars))


class FonASR:
    """Lazy-loaded, thread-safe ONNX Runtime ASR engine for Fon (16 kHz)."""

    def __init__(self, model_id: str = ASR_MODEL_ID, intra_threads: int = 2) -> None:
        self.model_id = model_id
        self.intra_threads = intra_threads
        self._lock = Lock()
        self._sess: ort.InferenceSession | None = None
        self._id_to_token: dict[int, str] = {}
        self._pad_token_id: int = 0
        self._unk_token_id: int | None = None
        self._input_name: str = "input_values"

    @property
    def is_loaded(self) -> bool:
        return self._sess is not None

    def load(self) -> None:
        """Download (if needed) and load the quantized MMS-300M Fongbe ONNX model."""
        if self.is_loaded:
            return
        with self._lock:
            if self.is_loaded:
                return
            onnx_path = hf_hub_download(self.model_id, filename=ASR_ONNX_FILE)
            cfg_path = hf_hub_download(self.model_id, filename=ASR_CONFIG_FILE)
            vocab_path = hf_hub_download(self.model_id, filename=ASR_VOCAB_FILE)

            cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
            raw_vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
            # MMS adapter vocabs are nested by language key (e.g. {"fon": {...}})
            token_to_id = raw_vocab.get("fon", raw_vocab) if isinstance(raw_vocab, dict) else raw_vocab
            self._id_to_token = {int(v): k for k, v in token_to_id.items()}
            self._pad_token_id = int(cfg.get("pad_token_id", token_to_id.get("[PAD]", 0)))
            self._unk_token_id = token_to_id.get("[UNK]")

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.intra_threads
            opts.inter_op_num_threads = 1

            self._sess = ort.InferenceSession(
                onnx_path,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._sess.get_inputs()[0].name

    def transcribe_bytes(self, audio_bytes: bytes) -> tuple[str, float, float]:
        """Transcribe raw audio bytes to Fon text. Returns (fon_text, duration_s, latency_ms)."""
        t0 = time.perf_counter()
        self.load()
        assert self._sess is not None

        waveform, duration_s = decode_audio_to_16k_mono(audio_bytes)
        if len(waveform) < 160:
            raise ValueError("Audio trop court pour être transcrit.")

        # Zero-mean unit-variance normalization expected by Wav2Vec2/MMS feature extractor
        std = float(np.std(waveform))
        if std > 1e-6:
            norm_wave = ((waveform - float(np.mean(waveform))) / std).astype(np.float32)
        else:
            norm_wave = waveform

        with self._lock:
            logits = self._sess.run(None, {self._input_name: norm_wave[np.newaxis, :]})[0][0]

        text = _ctc_greedy_decode(
            logits,
            self._id_to_token,
            pad_token_id=self._pad_token_id,
            unk_token_id=self._unk_token_id,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return text, round(duration_s, 2), latency_ms
