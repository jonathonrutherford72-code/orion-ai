# ORION AI — Unified Local Assistant (Orion & Lyra)

A private, voice-and-text local AI workstation for Windows combining **Ollama multi-model orchestration**, **autonomous live web search**, **permission-gated local file & command tools**, **Vulkan GPU photorealistic image generation**, **ControlNet OpenPose**, **Real-ESRGAN HD upscaling**, and **ComfyUI** integration.

## Features
- **⚡ AUTO Multi-Model Orchestrator (`router.py`):** Automatically routes each request across your installed Ollama models (`my-ai:latest`, `qwen3-abliterated:14b` for tough reasoning/planning/heavy coding, `qwen2.5:7b` for quick coding, `llama3.2-abliterate:3b` for fast voice turns), with a manual model switcher in the top bar.
- **🎙️ Celestial Voice HUD & Text Chat:** Animated **Orion & Lyra** constellation orb, hands-free microphone VAD + Push-to-Talk (Spacebar), local `faster-whisper` (`base.en`) speech-to-text, Orion/Lyra British neural voices (`edge-tts`), and 4 personality modes.
- **🌐 Autonomous Live Web Search (`web_tools.py`):** AI writes its own DuckDuckGo queries (`web_search`) and reads webpages (`fetch_webpage`), with a one-click offline toggle.
- **📁 Permission-Gated Local Computer Tools (`local_tools.py`):** Automatic read-only file inspection (`list_files`, `read_file`, `search_files`) plus interactive **Allow / Deny** permission cards before every `edit_file`, `write_file`, or PowerShell `run_command` (with automatic backups and Python syntax validation).
- **🎨 Vulkan GPU Image Studio (`image_gen.py` + `pose_extract.py`):**
  - **RealVisXL V5.0 Lightning (SDXL)** on AMD/Vulkan GPU via `stable-diffusion.cpp` (`sd-cli.exe`) with real-time step progress bar.
  - **Photoshop-style photo editing** via Vision-guided img2img (with safeguards blocking nude/sexualized edits of uploaded photos and minors).
  - **ControlNet OpenPose** (stick-figure skeleton extraction via YOLOv8n-Pose ONNX).
  - **Real-ESRGAN 2×/4× HD Upscaling** right from any generated image card.
- **🧩 ComfyUI Integration:** One-click launch from the Controls menu, sharing ORION's local checkpoints, ControlNet, and upscalers via `extra_model_paths.yaml`.
- **🧠 Personal Memory:** Persistent facts remembered across every conversation.

## Setup (Windows)
1. Install **Python 3.10+** and **[Ollama](https://ollama.com/download)**.
2. Pull your preferred local models in Ollama (e.g. `my-ai:latest`, `huihui_ai/qwen3-abliterated:14b`, `qwen2.5:7b`, `huihui_ai/llama3.2-abliterate:3b`).
3. Run `setup.bat` to create the virtual environment, install Python packages, and download image weights.
4. Run `run.bat` (opens `http://127.0.0.1:5050`).
