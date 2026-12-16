"""
ORION AI — Standalone Native Desktop GUI Application.

Runs ORION AI inside its own dedicated OS window (zero browser chrome,
zero Chrome/Edge tabs, zero visible terminal/CLI window):
  - Windows 10/11 : Native Edge WebView2 + Immersive Dark Title Bar + custom Taskbar icon
  - Automatically ensures Ollama is running silently in the background with VRAM optimizations
  - Hosts the FastAPI / Uvicorn backend embedded inside the app and shuts it down cleanly on close
"""
import ctypes
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

IS_WINDOWS = sys.platform == "win32"
HOST = "127.0.0.1"
PORT = 5050
APP_URL = f"http://{HOST}:{PORT}"
APP_TITLE = "YGGDRASIL AI"
ICON_ICO = BASE_DIR / "yggdrasil.ico" if (BASE_DIR / "yggdrasil.ico").exists() else (BASE_DIR / "orion_lyra.ico")

# Redirect stdout/stderr cleanly when launched windowless via pythonw.exe
LOG_DIR = BASE_DIR / "data"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = LOG_DIR / "desktop_app.log"
if sys.stdout is None or sys.stderr is None:
    _log_fh = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _log_fh
    if sys.stderr is None:
        sys.stderr = _log_fh


def _set_windows_app_id() -> None:
    if not IS_WINDOWS:
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("YGGDRASIL.Desktop.App")
    except Exception:
        pass


def _style_windows_window(title: str) -> None:
    """Apply Windows 10/11 Immersive Dark Title Bar, matching #03070d caption color, and custom icon."""
    if not IS_WINDOWS:
        return
    try:
        user32 = ctypes.windll.user32
        dwmapi = ctypes.windll.dwmapi

        hwnd = 0
        for _ in range(40):
            hwnd = user32.FindWindowW(None, title)
            if hwnd:
                break
            time.sleep(0.08)
        if not hwnd:
            return

        # 1. Immersive Dark Mode titlebar
        dark_val = ctypes.c_int(1)
        for attr in (20, 19):
            try:
                dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(dark_val), ctypes.sizeof(dark_val))
            except Exception:
                pass

        # 2. Match Windows 11 caption bar color to YGGDRASIL obsidian header (#060408 -> COLORREF 0x00080406)
        try:
            caption_color = ctypes.c_int(0x00080406)
            dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption_color), ctypes.sizeof(caption_color))
        except Exception:
            pass

        # 3. Apply custom Orion & Lyra icon to titlebar, Alt+Tab, and Taskbar
        if ICON_ICO.exists():
            IMAGE_ICON = 1
            LR_LOADFROMFILE = 0x0010
            LR_DEFAULTSIZE = 0x0040
            WM_SETICON = 0x0080
            ICON_SMALL = 0
            ICON_BIG = 1
            hicon_big = user32.LoadImageW(None, str(ICON_ICO), IMAGE_ICON, 48, 48, LR_LOADFROMFILE)
            hicon_small = user32.LoadImageW(None, str(ICON_ICO), IMAGE_ICON, 16, 16, LR_LOADFROMFILE)
            if not hicon_big:
                hicon_big = user32.LoadImageW(None, str(ICON_ICO), IMAGE_ICON, 0, 0, LR_LOADFROMFILE | LR_DEFAULTSIZE)
            if hicon_small:
                user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon_small)
            if hicon_big:
                user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon_big)
    except Exception:
        pass


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _stop_stale_port_5050() -> None:
    """Quietly stop any previous ORION AI instance still holding port 5050."""
    if not IS_WINDOWS or not _port_open(HOST, PORT):
        return
    try:
        cmd = (
            f"$pids = (Get-NetTCPConnection -LocalPort {PORT} -State Listen -ErrorAction SilentlyContinue)"
            ".OwningProcess | Select-Object -Unique; "
            f"foreach ($p in $pids) {{ if ($p -and $p -gt 0 -and $p -ne {os.getpid()}) "
            "{ Stop-Process -Id $p -Force -ErrorAction SilentlyContinue } }"
        )
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", cmd],
            creationflags=subprocess.CREATE_NO_WINDOW,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        for _ in range(15):
            if not _port_open(HOST, PORT, timeout=0.2):
                break
            time.sleep(0.15)
    except Exception:
        pass


def _ensure_ollama_running() -> None:
    """Start Ollama silently in the background with GPU VRAM optimizations if not already listening."""
    if _port_open("127.0.0.1", 11434, timeout=0.4):
        return
    env = os.environ.copy()
    env.setdefault("OLLAMA_FLASH_ATTENTION", "1")
    env.setdefault("OLLAMA_KV_CACHE_TYPE", "q8_0")
    kwargs: dict[str, Any] = {
        "env": env,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if IS_WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        subprocess.Popen(["ollama", "serve"], **kwargs)
    except Exception as e:
        print(f"[desktop] Could not auto-start Ollama: {e}")


class DesktopBridge:
    """JS-callable bridge exposed to the UI as window.pywebview.api."""

    def __init__(self) -> None:
        self._window: Any = None

    def attach(self, window: Any) -> None:
        self._window = window

    def is_desktop_app(self) -> bool:
        return True

    def open_external(self, url: str) -> bool:
        if url and url.startswith(("http://", "https://")):
            webbrowser.open(url)
            return True
        return False


def _start_embedded_uvicorn():
    import uvicorn
    import main as orion_main

    config = uvicorn.Config(
        orion_main.app,
        host=HOST,
        port=PORT,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    # Disable signal handlers since Uvicorn runs in a background thread
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    return server, thread


def _wait_for_server(timeout_sec: float = 12.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{APP_URL}/api/settings", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.12)
    return False


def launch_desktop_app() -> None:
    threading.Thread(target=_ensure_ollama_running, daemon=True).start()
    _stop_stale_port_5050()

    # Optional browser fallback via --web flag
    if "--web" in sys.argv:
        import uvicorn
        import main as orion_main
        threading.Timer(1.5, lambda: webbrowser.open(APP_URL)).start()
        uvicorn.run(orion_main.app, host=HOST, port=PORT)
        return

    try:
        import webview
    except ImportError:
        print("pywebview is not installed; falling back to default browser...")
        import uvicorn
        import main as orion_main
        threading.Timer(1.5, lambda: webbrowser.open(APP_URL)).start()
        uvicorn.run(orion_main.app, host=HOST, port=PORT)
        return

    _set_windows_app_id()
    server, server_thread = _start_embedded_uvicorn()
    _wait_for_server(timeout_sec=12.0)

    bridge = DesktopBridge()
    window = webview.create_window(
        title=APP_TITLE,
        url=APP_URL,
        js_api=bridge,
        width=1360,
        height=880,
        min_size=(960, 640),
        resizable=True,
        background_color="#060408",
        text_select=True,
    )
    bridge.attach(window)

    def _on_shown() -> None:
        if IS_WINDOWS:
            threading.Thread(target=_style_windows_window, args=(APP_TITLE,), daemon=True).start()

    window.events.shown += _on_shown

    start_kwargs: dict[str, Any] = {"private_mode": False}
    if IS_WINDOWS and ICON_ICO.exists():
        start_kwargs["icon"] = str(ICON_ICO)
    if IS_WINDOWS:
        start_kwargs["gui"] = "edgechromium"

    try:
        webview.start(**start_kwargs)
    except TypeError:
        start_kwargs.pop("icon", None)
        webview.start(**start_kwargs)
    finally:
        server.should_exit = True
        server_thread.join(timeout=3.0)


if __name__ == "__main__":
    launch_desktop_app()
