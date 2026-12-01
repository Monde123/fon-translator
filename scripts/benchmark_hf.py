import os
import time
import psutil
import ctranslate2
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

MODEL_ID = "finanfa-tech/nllb-fr-fon-v1"

def mem_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

def main():
    print(f"Initial RSS: {mem_mb():.1f} MB")
    t0 = time.perf_counter()
    model_path = snapshot_download(MODEL_ID)
    print(f"Downloaded/cached at: {model_path} ({time.perf_counter() - t0:.2f}s)")

    t1 = time.perf_counter()
    translator = ctranslate2.Translator(model_path, device="cpu", intra_threads=4, inter_threads=1)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    print(f"Loaded CT2 + Tokenizer in {time.perf_counter() - t1:.2f}s | RSS: {mem_mb():.1f} MB")

    def translate(text: str, src_lang: str, tgt_lang: str, beam_size: int = 4) -> tuple[str, float]:
        ts = time.perf_counter()
        tokenizer.src_lang = src_lang
        tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(text))
        res = translator.translate_batch(
            [tokens],
            target_prefix=[[tgt_lang]],
            beam_size=beam_size,
            max_decoding_length=128,
        )
        out_tokens = res[0].hypotheses[0]
        if out_tokens and out_tokens[0] == tgt_lang:
            out_tokens = out_tokens[1:]
        decoded = tokenizer.decode(tokenizer.convert_tokens_to_ids(out_tokens), skip_special_tokens=True)
        return decoded, (time.perf_counter() - ts) * 1000

    tests = [
        ("fra_Latn", "fon_Latn", "Bonjour, comment allez-vous aujourd'hui ?"),
        ("fra_Latn", "fon_Latn", "Le ministre est venu ici."),
        ("fra_Latn", "fon_Latn", "Je veux acheter du pain au marché."),
        ("fon_Latn", "fra_Latn", "yě jɛ kpo"),
        ("fon_Latn", "fra_Latn", "A fɔ́n ganjí à ?"),
        ("eng_Latn", "fon_Latn", "Hello, how are you today?"),
        ("eng_Latn", "fon_Latn", "I want to buy bread at the market."),
        ("fon_Latn", "eng_Latn", "A fɔ́n ganjí à ?"),
        ("eng_Latn", "fra_Latn", "Hello, how are you today?"),
        ("fra_Latn", "eng_Latn", "Bonjour, comment allez-vous aujourd'hui ?"),
    ]

    print("\n--- Direct Translations ---")
    for src, tgt, txt in tests:
        out, ms = translate(txt, src, tgt)
        print(f"[{src} -> {tgt}] ({ms:.0f} ms) {txt!r} => {out!r}")

    print("\n--- Pivot Translations (eng <-> fra <-> fon) ---")
    for txt in ["Hello, how are you today?", "I want to buy bread at the market."]:
        fr, ms1 = translate(txt, "eng_Latn", "fra_Latn")
        fon, ms2 = translate(fr, "fra_Latn", "fon_Latn")
        print(f"[eng -> fra -> fon] ({ms1+ms2:.0f} ms) {txt!r} -> {fr!r} => {fon!r}")

    for txt in ["A fɔ́n ganjí à ?", "yě jɛ kpo"]:
        fr, ms1 = translate(txt, "fon_Latn", "fra_Latn")
        en, ms2 = translate(fr, "fra_Latn", "eng_Latn")
        print(f"[fon -> fra -> eng] ({ms1+ms2:.0f} ms) {txt!r} -> {fr!r} => {en!r}")

    print(f"\nFinal RSS: {mem_mb():.1f} MB")

if __name__ == "__main__":
    main()
