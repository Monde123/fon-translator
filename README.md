# Fon Translator (`Fɔngbè ↔ Français ↔ English`)

Traducteur neuronal bidirectionnel **Fongbe (`fon`) ↔ Français (`fr`) ↔ Anglais (`en`)**, conçu pour tourner **100 % sur CPU** et sur des machines à mémoire limitée (ex. **8 Go de RAM**).

## Choix d'architecture & Performance CPU

- **Modèle Hugging Face** : [`finanfa-tech/nllb-fr-fon-v1`](https://huggingface.co/finanfa-tech/nllb-fr-fon-v1) (fine-tuning de `facebook/nllb-200-distilled-600M` sur 63 458 paires + 1 126 paires d'or, quantifié **INT8** au format **CTranslate2**, ~591 Mo sur disque).
- **Sans PyTorch au runtime** : utilise uniquement `ctranslate2` + `transformers` (tokenizer) + `sentencepiece`.
- **Empreinte mémoire mesurée** : ~843–892 Mo de RAM RSS une fois chargé.
- **Latence CPU mesurée** : ~0.4 s à ~1.2 s par phrase (`beam_size=4`).
- **Routage intelligent** :
  - `fr ↔ fon`, `fr ↔ en` : traduction directe (`direct`).
  - `en ↔ fon` : mode `pivot` via le français par défaut (`en → fr → fon` / `fon → fr → en`) pour bénéficier pleinement du fine-tuning `fr ↔ fon` sans charger un second modèle en RAM, ou mode `direct` (1 passe).
- **Normalisation Unicode Fon** : normalisation NFC des tons et caractères spéciaux (`ɔ`, `ɛ`, `ɖ`, `ɲ`, `ɣ`, tons haut/bas/montant) et découpage par phrases/paragraphes.

## Installation

```powershell
cd D:\dev\fon-translator
D:\dev\fon-translator\.venv\Scripts\python.exe -m pip install -e .
```

## Utilisation

### 1. Interface Web & API FastAPI

```powershell
D:\dev\fon-translator\.venv\Scripts\python.exe -m fon_translator.cli --serve --port 8000
```

Ouvrir [http://127.0.0.1:8000](http://127.0.0.1:8000) pour accéder à l'interface web (avec clavier virtuel Fon `ɔ ɛ ɖ ɲ ɣ` et tons) ou [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) pour la documentation OpenAPI.

### 2. Ligne de commande (CLI)

```powershell
# Français -> Fon
D:\dev\fon-translator\.venv\Scripts\python.exe -m fon_translator.cli "Je veux acheter du pain au marché." -s fr -t fon --stats

# Fon -> Français
D:\dev\fon-translator\.venv\Scripts\python.exe -m fon_translator.cli "A fɔ́n ganjí à ?" -s fon -t fr

# Anglais -> Fon (pivot via français)
D:\dev\fon-translator\.venv\Scripts\python.exe -m fon_translator.cli "Hello, how are you today?" -s en -t fon

# Mode interactif (REPL)
D:\dev\fon-translator\.venv\Scripts\python.exe -m fon_translator.cli -i -s fr -t fon

# Traduction d'un fichier audio Fon -> Français ou Anglais (ASR ONNX + NLLB)
D:\dev\fon-translator\.venv\Scripts\python.exe -m fon_translator.cli --audio note_vocale.ogg -t fr --stats
D:\dev\fon-translator\.venv\Scripts\python.exe -m fon_translator.cli --audio note_vocale.ogg -t en --stats
```

### 3. Audio Fon → Français / Anglais (ASR + Traduction)

Le module `fon_translator.asr` utilise `Inebranlable/mms-300m-fongbe-onnx` (ONNX Runtime CPU) et `PyAV` (`.ogg`, `.wav`, `.mp3`, `.m4a`, `.webm`) :

- **Interface Web** : boutons **🎤 Dicter (Fon)** et **📁 Importer audio** sur `http://127.0.0.1:8000`.
- **API REST** : `POST /api/asr` (`multipart/form-data` avec `file`, `target_lang=fr|en|fon`, `beam_size`, `strategy=pivot|direct`).

### 4. Bibliothèque Python

```python
from fon_translator import FonTranslator

translator = FonTranslator()
res = translator.translate("Bonjour, comment allez-vous ?", source_lang="fr", target_lang="fon")
print(res.translated_text, f"({res.latency_ms} ms)")
```

## Tests

```powershell
D:\dev\fon-translator\.venv\Scripts\pytest.exe -v
```
