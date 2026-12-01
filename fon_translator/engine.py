"""CTranslate2 INT8 translation engine optimized for CPU-only execution."""

from __future__ import annotations

import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Iterable

import ctranslate2
import psutil
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from fon_translator.config import LANGUAGES, TranslatorConfig, resolve_language
from fon_translator.normalizer import detect_language, normalize_text, split_paragraphs_and_sentences


@dataclass(slots=True)
class TranslationResult:
    """Structured translation output with latency and routing metadata."""

    source_text: str
    translated_text: str
    source_lang: str
    target_lang: str
    route: str  # e.g. "direct" or "pivot:fr"
    latency_ms: float
    cached: bool = False


class FonTranslator:
    """Thread-safe, CPU-optimized Fon <-> French <-> English translator."""

    def __init__(self, config: TranslatorConfig | None = None) -> None:
        self.config = config or TranslatorConfig()
        self._lock = Lock()
        self._translator: ctranslate2.Translator | None = None
        self._tokenizer = None
        self._model_dir: str | None = None
        self._load_time_s: float | None = None
        self._cache: OrderedDict[tuple[str, str, str, int, str], str] = OrderedDict()

    @property
    def is_loaded(self) -> bool:
        return self._translator is not None and self._tokenizer is not None

    def load(self) -> None:
        """Download (if needed) and load the INT8 CTranslate2 model + tokenizer into RAM."""
        if self.is_loaded:
            return
        with self._lock:
            if self.is_loaded:
                return
            t0 = time.perf_counter()
            model_dir = self.config.model_path or snapshot_download(self.config.model_id)
            self._model_dir = model_dir
            self._translator = ctranslate2.Translator(
                model_dir,
                device=self.config.device,
                compute_type=self.config.compute_type,
                intra_threads=self.config.intra_threads,
                inter_threads=self.config.inter_threads,
            )
            self._tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self._load_time_s = time.perf_counter() - t0

    def _translate_sentences_direct(
        self,
        sentences: list[str],
        src_code: str,
        tgt_code: str,
        beam_size: int,
    ) -> list[str]:
        """Run a single CTranslate2 batch for a list of sentences."""
        self.load()
        assert self._translator is not None and self._tokenizer is not None

        src_nllb = LANGUAGES[src_code]["nllb"]
        tgt_nllb = LANGUAGES[tgt_code]["nllb"]

        with self._lock:
            self._tokenizer.src_lang = src_nllb
            tokenized_batch = [
                self._tokenizer.convert_ids_to_tokens(self._tokenizer.encode(s))
                for s in sentences
            ]

        results = self._translator.translate_batch(
            tokenized_batch,
            target_prefix=[[tgt_nllb]] * len(tokenized_batch),
            beam_size=beam_size,
            max_decoding_length=self.config.max_decoding_length,
        )

        outputs: list[str] = []
        for res in results:
            tokens = res.hypotheses[0]
            if tokens and tokens[0] == tgt_nllb:
                tokens = tokens[1:]
            decoded = self._tokenizer.decode(
                self._tokenizer.convert_tokens_to_ids(tokens),
                skip_special_tokens=True,
            )
            outputs.append(normalize_text(decoded))
        return outputs

    def translate(
        self,
        text: str,
        source_lang: str = "auto",
        target_lang: str = "fr",
        beam_size: int | None = None,
        strategy: str | None = None,
    ) -> TranslationResult:
        """Translate text between Fon ('fon'), French ('fr'), and English ('en')."""
        cleaned = normalize_text(text)
        tgt = resolve_language(target_lang)
        src = detect_language(cleaned) if source_lang.strip().lower() == "auto" else resolve_language(source_lang)

        if not cleaned:
            return TranslationResult(
                source_text=text,
                translated_text="",
                source_lang=src,
                target_lang=tgt,
                route="noop",
                latency_ms=0.0,
            )

        if src == tgt:
            return TranslationResult(
                source_text=cleaned,
                translated_text=cleaned,
                source_lang=src,
                target_lang=tgt,
                route="identity",
                latency_ms=0.0,
            )

        eff_beam = beam_size if beam_size is not None else self.config.beam_size
        eff_strategy = strategy or self.config.en_fon_strategy
        use_pivot = (
            eff_strategy == "pivot"
            and {src, tgt} == {"en", "fon"}
        )
        route = "pivot:fr" if use_pivot else "direct"

        cache_key = (cleaned, src, tgt, eff_beam, route)
        if self.config.cache_size > 0 and cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return TranslationResult(
                source_text=cleaned,
                translated_text=self._cache[cache_key],
                source_lang=src,
                target_lang=tgt,
                route=route,
                latency_ms=0.1,
                cached=True,
            )

        t0 = time.perf_counter()
        paragraphs = split_paragraphs_and_sentences(cleaned)
        flat_sentences = [s for para in paragraphs for s in para]

        if use_pivot:
            mid = self._translate_sentences_direct(flat_sentences, src, "fr", eff_beam)
            translated_flat = self._translate_sentences_direct(mid, "fr", tgt, eff_beam)
        else:
            translated_flat = self._translate_sentences_direct(flat_sentences, src, tgt, eff_beam)

        # Reconstruct paragraphs with original newline structure
        rebuilt_paragraphs: list[str] = []
        idx = 0
        for para in paragraphs:
            count = len(para)
            rebuilt_paragraphs.append(" ".join(translated_flat[idx : idx + count]))
            idx += count
        final_text = "\n".join(rebuilt_paragraphs)

        latency_ms = (time.perf_counter() - t0) * 1000.0

        if self.config.cache_size > 0:
            self._cache[cache_key] = final_text
            if len(self._cache) > self.config.cache_size:
                self._cache.popitem(last=False)

        return TranslationResult(
            source_text=cleaned,
            translated_text=final_text,
            source_lang=src,
            target_lang=tgt,
            route=route,
            latency_ms=round(latency_ms, 2),
            cached=False,
        )

    def translate_batch(
        self,
        texts: Iterable[str],
        source_lang: str = "fr",
        target_lang: str = "fon",
        beam_size: int | None = None,
        strategy: str | None = None,
    ) -> list[TranslationResult]:
        """Translate an iterable of texts sequentially (low peak RAM)."""
        return [
            self.translate(t, source_lang=source_lang, target_lang=target_lang, beam_size=beam_size, strategy=strategy)
            for t in texts
        ]

    def stats(self) -> dict[str, object]:
        """Return runtime memory, thread, and cache diagnostics."""
        rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        return {
            "model_id": self.config.model_id,
            "loaded": self.is_loaded,
            "load_time_s": round(self._load_time_s, 2) if self._load_time_s is not None else None,
            "rss_mb": round(rss_mb, 1),
            "device": self.config.device,
            "compute_type": self.config.compute_type,
            "intra_threads": self.config.intra_threads,
            "beam_size": self.config.beam_size,
            "en_fon_strategy": self.config.en_fon_strategy,
            "cache_entries": len(self._cache),
        }
