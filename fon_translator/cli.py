"""Command-line interface for Fon Translator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fon_translator.config import TranslatorConfig, resolve_language
from fon_translator.engine import FonTranslator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fon-translate",
        description="CPU-optimized Fon (Fongbe) <-> French <-> English translator.",
    )
    parser.add_argument("text", nargs="?", help="Text to translate (omit for --interactive or --serve).")
    parser.add_argument("-s", "--source", default="auto", help="Source language: fon, fr, en, or auto (default: auto).")
    parser.add_argument("-t", "--target", default="fon", help="Target language: fon, fr, en (default: fon).")
    parser.add_argument("--beam", type=int, default=4, help="Beam size (1=fastest, 4=balanced). Default: 4.")
    parser.add_argument("--threads", type=int, default=None, help="CPU intra_threads override.")
    parser.add_argument(
        "--strategy",
        choices=["pivot", "direct"],
        default="pivot",
        help="Strategy for en<->fon: 'pivot' via French (higher quality) or 'direct' (faster). Default: pivot.",
    )
    parser.add_argument("-f", "--file", type=Path, help="Translate a text file line by line.")
    parser.add_argument("--audio", type=Path, help="Transcribe a Fon audio file (.ogg, .wav, .mp3, .m4a, .webm) and translate to --target.")
    parser.add_argument("-o", "--output", type=Path, help="Output file path (used with --file or --audio).")
    parser.add_argument("-i", "--interactive", action="store_true", help="Start interactive REPL mode.")
    parser.add_argument("--serve", action="store_true", help="Start the FastAPI web server + UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Host for --serve (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Port for --serve (default: 8000).")
    parser.add_argument("--stats", action="store_true", help="Print latency and memory stats after translation.")
    return parser


def run_interactive(translator: FonTranslator, src: str, tgt: str) -> None:
    print("Fon Translator — Interactive Mode (CPU INT8)")
    print("Commands: /lang <src> <tgt> | /swap | /stats | /quit")
    print(f"Current direction: {src} -> {tgt}\n")

    translator.load()
    while True:
        try:
            line = input(f"[{src} -> {tgt}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not line:
            continue
        if line in ("/quit", "/exit", ":q"):
            break
        if line == "/swap":
            if src != "auto":
                src, tgt = tgt, src
                print(f"Swapped: {src} -> {tgt}")
            else:
                print("Cannot swap when source is 'auto'. Use /lang <src> <tgt>.")
            continue
        if line.startswith("/lang "):
            parts = line.split()
            if len(parts) == 3:
                src, tgt = parts[1], parts[2]
                print(f"Direction set to: {src} -> {tgt}")
            else:
                print("Usage: /lang <src> <tgt>  (e.g. /lang fr fon)")
            continue
        if line == "/stats":
            print(translator.stats())
            continue

        res = translator.translate(line, source_lang=src, target_lang=tgt)
        print(f"  => {res.translated_text}  ({res.latency_ms:.0f} ms, {res.route})")


def main(argv: list[str] | None = None) -> int:
    # Ensure UTF-8 output on Windows consoles for Fon characters (ɔ, ɛ, ɖ, tones)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = build_parser().parse_args(argv)

    if args.serve:
        import uvicorn
        from fon_translator.api import create_app

        app = create_app()
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    cfg = TranslatorConfig(
        beam_size=args.beam,
        en_fon_strategy=args.strategy,
    )
    if args.threads is not None:
        cfg.intra_threads = max(1, args.threads)

    translator = FonTranslator(cfg)

    if args.interactive:
        run_interactive(translator, args.source, args.target)
        return 0

    if args.audio:
        from fon_translator.asr import FonASR

        tgt = resolve_language(args.target)
        audio_bytes = args.audio.read_bytes()
        asr = FonASR(intra_threads=cfg.intra_threads)
        fon_text, duration_s, asr_ms = asr.transcribe_bytes(audio_bytes)
        print(f"[fon] {fon_text}")

        final_out = fon_text
        if tgt != "fon" and fon_text:
            res = translator.translate(fon_text, source_lang="fon", target_lang=tgt)
            final_out = res.translated_text
            print(f"[{tgt}] {final_out}")
            if args.stats:
                print(
                    f"\n[asr duration={duration_s}s latency={asr_ms:.0f}ms] "
                    f"[translate latency={res.latency_ms:.0f}ms route={res.route}] {translator.stats()}",
                    file=sys.stderr,
                )
        elif args.stats:
            print(f"\n[asr duration={duration_s}s latency={asr_ms:.0f}ms]", file=sys.stderr)

        if args.output:
            args.output.write_text(final_out, encoding="utf-8")
            print(f"Saved output to {args.output}")
        return 0

    if args.file:
        content = args.file.read_text(encoding="utf-8")
        res = translator.translate(content, source_lang=args.source, target_lang=args.target)
        if args.output:
            args.output.write_text(res.translated_text, encoding="utf-8")
            print(f"Saved translation to {args.output} ({res.latency_ms:.0f} ms)")
        else:
            print(res.translated_text)
        if args.stats:
            print(f"\n[stats] {translator.stats()}", file=sys.stderr)
        return 0

    if args.text:
        res = translator.translate(args.text, source_lang=args.source, target_lang=args.target)
        print(res.translated_text)
        if args.stats:
            print(f"[latency={res.latency_ms:.0f}ms route={res.route} cached={res.cached}] {translator.stats()}", file=sys.stderr)
        return 0

    build_parser().print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
