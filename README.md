# ORION — Private Neural Assistant

A voice-first personal AI that runs on your own Windows PC. Talk to it hands-free (or type), and it answers in a natural British voice. It can also generate images locally.

- **Brain:** local LLM via [Ollama](https://ollama.com) (`huihui_ai/llama3.2-abliterate:3b`, an uncensored Llama 3.2 3B)
- **Ears:** local speech-to-text with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (`base.en`) — audio never leaves your machine
- **Voice:** two British neural voices, **Orion** (male) and **Lyra** (female), via `edge-tts`
- **Personality Modes:** dropdown selector for **Composed** (British wit), **Candid** (brutally blunt), **Unhinged** (wild, raw & unfiltered), and **Alluring** (bold & teasing)
- **Images:** local Stable Diffusion (LCM DreamShaper v7, CPU) with 18+ / NSFW artistic & exotic rendering permanently enabled

## Requirements

- Windows 10/11
- Python 3.10+ and [Ollama](https://ollama.com/download)
- ~8 GB free disk for models; 8 GB+ RAM recommended
- Internet connection for the voice (text-to-speech) only

## Install

```bat
setup.bat
```

This creates a virtual environment, installs dependencies, and downloads the language model (~2.2 GB) and image model (~4 GB).

## Run

```bat
run.bat
```

Then open http://127.0.0.1:5000 in Chrome or Edge.

- **🎙️ VOICE HUD / 💬 TEXT CHAT toggle:** switch anytime between the hands-free voice orb HUD and a dedicated, silent full-screen written chat workspace
- **START** / click the orb: hands-free conversation
- **Hold Space** or **HOLD TO TALK**: push-to-talk
- **Esc** or click the orb while it speaks: interrupt
- **🎨 IMAGE button** (or `/imagine ...`, `"draw / paint / generate an image of …"`): generate a picture locally inline in chat, with full-size view and PNG download

## Performance

Measured on an AMD Ryzen 5 3500U with ~6 GB RAM:

| Step | Time |
|---|---|
| Speech-to-text | ~2 s |
| Reply begins (model warm) | ~1–4 s |
| Short spoken reply complete | ~7–9 s |
| Image generation (512×512) | ~3–4 min |

Faster CPUs, more RAM, or a supported GPU will be considerably quicker.

## Content policy

The assistant is configured to discuss any topic without disclaimers, and the image generator has no safety checker, so adult nudity is allowed. **Prompts combining minors with nudity or sexual content are refused.** That check is keyword-based; you are responsible for how you use this software, including images of real people.

## Third-party components and licenses

This repository contains only ORION's own code. Models are downloaded at setup time and remain under their own licenses:

| Component | License | Notes |
|---|---|---|
| Llama 3.2 (abliterated variant) | Llama 3.2 Community License | Commercial use allowed with conditions, incl. Meta's Acceptable Use Policy and "Built with Llama" attribution if distributed |
| LCM DreamShaper v7 | CreativeML OpenRAIL-M | Commercial use allowed with use-based restrictions |
| faster-whisper / Whisper | MIT | |
| edge-tts | See project license | Uses Microsoft Edge's online read-aloud service, which is not licensed for commercial products. For a commercial release, switch to Azure Speech (same voices, paid) or an offline TTS. |

## Configuration

Settings are saved in `data/settings.json` (created on first run): `user_name`, `gender` (`male`/`female`), `personality` (`composed`/`candid`/`unhinged`/`alluring`), `ui_mode` (`voice`/`text`), `model`, `whisper_model`, `speak_replies`.

## Copyright

Copyright © 2026. All rights reserved.
