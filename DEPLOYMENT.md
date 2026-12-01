# Déploiement gratuit & Intégration dans votre Bot WhatsApp

Ce guide explique comment héberger gratuitement l'API **Fon Translator** (`fon ↔ fr ↔ en`, texte + audio `.ogg/.wav/.mp3`) et l'intégrer dans votre bot WhatsApp existant.

---

## 1. Alternatives d'hébergement gratuit (adaptées à ~850 Mo – 1,3 Go RAM)

| Plateforme | RAM / CPU gratuits | Carte bancaire | Remarques |
|---|---|---|---|
| **Hugging Face Spaces (Docker)** *(Recommandé)* | **16 Go RAM**, 2 vCPU | **Non** | Créez un Space SDK `Docker`, poussez ce dépôt avec l'en-tête YAML ci-dessous dans `README.md`. Veille après inactivité. |
| **Google Cloud Run** | 1–2 Go RAM, 2M req/mois | Oui (vérif.) | Serverless, scale-to-zero, URL HTTPS immédiate. |
| **Oracle Cloud Always Free** | Jusqu'à 24 Go RAM / 4 ARM vCPU | Oui (vérif.) | VPS 24/7 sans veille (Always-On). |
| **Cloudflare Tunnel (`cloudflared`)** | Ressources de votre PC | **Non** | Expose votre serveur local (`127.0.0.1:8000`) en HTTPS public instantanément. |

> **Note :** Évitez les offres gratuites à 512 Mo RAM (Render Free, Koyeb Eco), insuffisantes pour charger NLLB + ONNX TTS/ASR.

### En-tête YAML pour Hugging Face Spaces (`README.md` du Space)

```yaml
---
title: Fon Translator API
emoji: 🗣️
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
---
```

---

## 2. Variables d'environnement (CORS & Sécurité)

| Variable | Défaut | Description |
|---|---|---|
| `FON_CORS_ORIGINS` | `*` | Origines autorisées séparées par des virgules (ex. `https://monapp.com,http://localhost:3000`). |
| `FON_API_KEY` | *(vide)* | Si définie, exige le header `X-API-Key: <votre_cle>` sur `/api/translate`, `/api/batch`, `/api/tts`, `/api/asr`, `/api/translate-and-speak`. |
| `FON_PRELOAD` | `0` (`1` dans Docker) | Précharge le modèle de traduction au démarrage du serveur. |

---

## 3. Intégration dans votre Bot WhatsApp existant

### Cas A : L'utilisateur envoie une note vocale WhatsApp (`.ogg` Opus) en Fon

```python
import requests

with open("note_vocale_whatsapp.ogg", "rb") as f:
    r = requests.post(
        "https://VOTRE-URL-API/api/asr",
        headers={"X-API-Key": "VOTRE_CLE"},  # si FON_API_KEY est activée
        files={"file": ("voice.ogg", f, "audio/ogg")},
        data={"target_lang": "fr"},
    )
data = r.json()
# data["fon_text"]        -> transcription en Fon
# data["translated_text"] -> requête comprise en Français pour votre bot métier
```

### Cas B : Votre bot répond en Français → Texte Fon + Note vocale `.ogg` (Opus)

```python
import base64
import requests

r = requests.post(
    "https://VOTRE-URL-API/api/translate-and-speak",
    headers={"X-API-Key": "VOTRE_CLE"},
    json={
        "text": "Le meilleur prix du maïs aujourd'hui est à Bohicon : 250 FCFA le kilo.",
        "source_lang": "fr",
        "format": "ogg",
    },
)
res = r.json()
fon_text = res["fon_text"]
ogg_bytes = base64.b64decode(res["audio_base64"])
```
