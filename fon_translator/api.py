"""FastAPI REST API and Web UI server for Fon Translator (Text, TTS, and ASR)."""

from __future__ import annotations

import base64
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from fon_translator.asr import FonASR
from fon_translator.config import LANGUAGES, TranslatorConfig, resolve_language
from fon_translator.engine import FonTranslator
from fon_translator.tts import FonTTS

STATIC_DIR = Path(__file__).resolve().parent / "static"

_AUDIO_MIME = {
    "wav": "audio/wav",
    "ogg": "audio/ogg",
    "mp3": "audio/mpeg",
}


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Text to translate.")
    source_lang: str = Field("auto", description="Source language: fon, fr, en, or auto.")
    target_lang: str = Field("fon", description="Target language: fon, fr, or en.")
    beam_size: int = Field(4, ge=1, le=8, description="Beam search width (1=fast, 4=balanced).")
    strategy: Literal["pivot", "direct"] = Field("pivot", description="En<->Fon strategy: pivot (via French) or direct.")


class TranslateResponse(BaseModel):
    source_text: str
    translated_text: str
    source_lang: str
    target_lang: str
    route: str
    latency_ms: float
    cached: bool
    rss_mb: float


class BatchTranslateRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)
    source_lang: str = "fr"
    target_lang: str = "fon"
    beam_size: int = Field(4, ge=1, le=8)
    strategy: Literal["pivot", "direct"] = "pivot"


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="Fon text to synthesize.")
    length_scale: float = Field(1.0, ge=0.5, le=2.0, description="Speech speed factor (1.0=normal).")
    format: Literal["wav", "ogg", "mp3"] = Field("wav", description="Output audio format: wav, ogg (WhatsApp Opus), or mp3.")


class TranslateAndSpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="Source text (e.g. French bot reply) to translate to Fon and speak.")
    source_lang: str = Field("fr", description="Source language: fr, en, fon, or auto.")
    beam_size: int = Field(4, ge=1, le=8)
    strategy: Literal["pivot", "direct"] = "pivot"
    format: Literal["wav", "ogg", "mp3"] = Field("ogg", description="Output audio format: ogg (WhatsApp Opus), wav, or mp3.")
    length_scale: float = Field(1.0, ge=0.5, le=2.0)


class ASRResponse(BaseModel):
    fon_text: str
    translated_text: str
    target_lang: str
    route: str
    duration_s: float
    asr_latency_ms: float
    translate_latency_ms: float


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("FON_CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [o.strip() for o in raw.split(",") if o.strip()]


def create_app(
    translator: FonTranslator | None = None,
    tts: FonTTS | None = None,
    asr: FonASR | None = None,
    preload: bool = True,
    api_key: str | None = None,
) -> FastAPI:
    engine = translator or FonTranslator(TranslatorConfig())
    tts_engine = tts or FonTTS()
    asr_engine = asr or FonASR()
    expected_key = api_key if api_key is not None else os.getenv("FON_API_KEY", "").strip()

    def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if expected_key and x_api_key != expected_key:
            raise HTTPException(status_code=401, detail="Clé API invalide ou manquante (X-API-Key).")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if preload:
            engine.load()
        yield

    app = FastAPI(
        title="Fon Translator API",
        description="CPU-optimized Fon (Fongbe) <-> French <-> English translation, TTS (WAV/OGG), and ASR API.",
        version="0.2.0",
        lifespan=lifespan,
    )

    cors_origins = _parse_cors_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=cors_origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "tts_loaded": tts_engine.is_loaded,
            "asr_loaded": asr_engine.is_loaded,
            **engine.stats(),
        }

    @app.get("/api/languages")
    def languages():
        return {"languages": LANGUAGES}

    @app.post("/api/translate", response_model=TranslateResponse, dependencies=[Depends(verify_api_key)])
    def translate(req: TranslateRequest):
        try:
            res = engine.translate(
                req.text,
                source_lang=req.source_lang,
                target_lang=req.target_lang,
                beam_size=req.beam_size,
                strategy=req.strategy,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        stats = engine.stats()
        return TranslateResponse(
            source_text=res.source_text,
            translated_text=res.translated_text,
            source_lang=res.source_lang,
            target_lang=res.target_lang,
            route=res.route,
            latency_ms=res.latency_ms,
            cached=res.cached,
            rss_mb=float(stats["rss_mb"]),
        )

    @app.post("/api/batch", dependencies=[Depends(verify_api_key)])
    def translate_batch(req: BatchTranslateRequest):
        try:
            results = engine.translate_batch(
                req.texts,
                source_lang=req.source_lang,
                target_lang=req.target_lang,
                beam_size=req.beam_size,
                strategy=req.strategy,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "results": [
                {
                    "source_text": r.source_text,
                    "translated_text": r.translated_text,
                    "source_lang": r.source_lang,
                    "target_lang": r.target_lang,
                    "route": r.route,
                    "latency_ms": r.latency_ms,
                    "cached": r.cached,
                }
                for r in results
            ]
        }

    @app.post("/api/tts", dependencies=[Depends(verify_api_key)])
    def text_to_speech(req: TTSRequest):
        try:
            audio_bytes, sample_rate, duration_s = tts_engine.synthesize_wav(
                req.text,
                length_scale=req.length_scale,
                audio_format=req.format,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return Response(
            content=audio_bytes,
            media_type=_AUDIO_MIME[req.format],
            headers={
                "X-Sample-Rate": str(sample_rate),
                "X-Duration-Seconds": f"{duration_s:.2f}",
                "X-Audio-Format": req.format,
            },
        )

    @app.post("/api/asr", response_model=ASRResponse, dependencies=[Depends(verify_api_key)])
    async def speech_to_text(
        file: UploadFile = File(..., description="Audio file (.ogg, .wav, .mp3, .m4a, .webm)"),
        target_lang: str = Form("fr", description="Translate transcribed Fon text to: fr, en, or fon (no translation)."),
        beam_size: int = Form(4),
        strategy: Literal["pivot", "direct"] = Form("pivot"),
    ):
        raw_bytes = await file.read()
        try:
            tgt = resolve_language(target_lang)
            fon_text, duration_s, asr_ms = asr_engine.transcribe_bytes(raw_bytes)
            translated_text = fon_text
            translate_ms = 0.0
            route = "asr-only"
            if tgt != "fon" and fon_text:
                tr = engine.translate(
                    fon_text,
                    source_lang="fon",
                    target_lang=tgt,
                    beam_size=beam_size,
                    strategy=strategy,
                )
                translated_text = tr.translated_text
                translate_ms = tr.latency_ms
                route = tr.route
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return ASRResponse(
            fon_text=fon_text,
            translated_text=translated_text,
            target_lang=tgt,
            route=route,
            duration_s=duration_s,
            asr_latency_ms=asr_ms,
            translate_latency_ms=translate_ms,
        )

    @app.post("/api/translate-and-speak", dependencies=[Depends(verify_api_key)])
    def translate_and_speak(req: TranslateAndSpeakRequest):
        try:
            tr = engine.translate(
                req.text,
                source_lang=req.source_lang,
                target_lang="fon",
                beam_size=req.beam_size,
                strategy=req.strategy,
            )
            audio_bytes, sample_rate, duration_s = tts_engine.synthesize_wav(
                tr.translated_text,
                length_scale=req.length_scale,
                audio_format=req.format,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "source_text": tr.source_text,
            "source_lang": tr.source_lang,
            "fon_text": tr.translated_text,
            "format": req.format,
            "mime_type": _AUDIO_MIME[req.format],
            "sample_rate": sample_rate,
            "duration_s": round(duration_s, 2),
            "translate_latency_ms": tr.latency_ms,
            "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
        }

    return app


_preload_env = os.getenv("FON_PRELOAD", "0").strip().lower() in ("1", "true", "yes")
app = create_app(preload=_preload_env)
