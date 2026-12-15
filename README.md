# ORION AI — Unified Local Assistant (Orion & Lyra)

A private, standalone cross-platform (**Windows, macOS, and Linux**) voice-and-text local AI desktop application combining **Ollama multi-model orchestration**, **autonomous multi-step agent execution**, **multiple cross-referenced conversations**, **live web search**, **permission-gated local file & command tools**, **Vulkan GPU photorealistic image generation**, **ControlNet OpenPose**, **Real-ESRGAN HD upscaling**, and **ComfyUI** integration.

## Features
- **🖥️ Standalone Native Desktop App (`desktop_app.py`):** Launches inside its own dedicated OS window (`pywebview` — Edge WebView2 on Windows, WKWebView on macOS, GTK/Qt WebKit on Linux) with zero browser tabs and zero terminal windows.
- **💬 Multi-Conversation Workspace & Collapsible Right Sidebar:** Run multiple independent chats side-by-side (`+ NEW`, switch, rename, delete), with full-conversation memory + rolling summaries, chat-scoped **Clear Chat**, and cross-chat reference tools (`list_conversations`, `read_conversation`) so ORION can reference your other conversations on demand.
- **⚡ AUTO Multi-Model Orchestrator (`router.py`):** Automatically routes coding & local agent tasks (`qwen2.5-coder:7b`), flagship chat/vision (`my-ai:latest`), and instant voice turns (`llama3.2-abliterate:3b`), with live GPU/CPU heartbeat tracking and an instant **⏹ STOP** button.
- **🎙️ Celestial Voice HUD & Text Chat:** Animated **Orion & Lyra** constellation orb, hands-free microphone VAD + Push-to-Talk (Spacebar), local `faster-whisper` (`base.en`) speech-to-text, Orion/Lyra neural voices (`edge-tts`), and 4 personality modes.
- **🌐 Autonomous Live Web Search (`web_tools.py`):** Autonomous DuckDuckGo search (`web_search`) and webpage reading (`fetch_webpage`) with a one-click offline toggle.
- **📁 Permission-Gated Local Computer Tools (`local_tools.py`):** Cross-platform read-only inspection (`list_files`, `read_file`, `search_files`) plus auto-minimizing **Allow / Deny** permission cards before every `edit_file`, `write_file`, or shell `run_command` (PowerShell on Windows, bash/sh on macOS & Linux).
- **🎨 Local Image Studio (`image_gen.py` + `pose_extract.py`):**
  - **RealVisXL V5.0 Lightning (SDXL)** on Vulkan GPU via `stable-diffusion.cpp` (with PyTorch diffusers fallback on macOS/Linux/CPU).
  - **Photoshop-style photo editing**, **ControlNet OpenPose**, **Real-ESRGAN 2×/4× HD upscaling**, and **ComfyUI** integration.
- **🧠 Personal Memory:** Persistent facts remembered across every conversation.

## Installation

### Prerequisites (All Platforms)
1. Install **[Python 3.10+](https://www.python.org/downloads/)** and **[Ollama](https://ollama.com/download)**.
2. Pull your preferred local models in Ollama, e.g.:
   ```bash
   ollama pull qwen2.5-coder:7b
   ollama pull huihui_ai/llama3.2-abliterate:3b
   ollama pull huihui_ai/qwen2.5-vl-abliterated:3b
   ```

### Windows (One-Click Installer)
1. Download **`install.exe`** from the **[Latest GitHub Release](https://github.com/jonathonrutherford72-code/orion-ai/releases/latest)**.
2. Double-click **`install.exe`** — the GUI wizard installs ORION AI cleanly into `%LOCALAPPDATA%\Programs\ORION AI` (or any folder you choose), sets up the Python virtual environment, and creates **Desktop** & **Start Menu** shortcuts for the standalone desktop app.
3. *(Developers)* Run `build_installer.bat` anytime to rebuild `dist\install.exe`.

### macOS & Linux (One-Command Installer)
Run in Terminal:
```bash
curl -fsSL https://raw.githubusercontent.com/jonathonrutherford72-code/orion-ai/main/install.sh | bash
```
This installs ORION AI into `~/Applications/ORION AI` (macOS, with an `ORION AI.app` launcher) or `~/.local/share/orion-ai` (Linux, with a `.desktop` application entry), creates the Python `venv`, and installs all dependencies.
