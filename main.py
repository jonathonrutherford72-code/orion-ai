"""
ORION AI - Unified Local Assistant
Merges ORION (Voice HUD, Text Chat, Whisper STT, Edge-TTS, File/Photo Uploads, Local Stable Diffusion)
with all-uncensored-ai (my-ai Qwen3.5-9B unified vision+tools brain, autonomous DuckDuckGo web search &
webpage reading, model switching, and personal memory).
"""
import asyncio
import base64
import datetime
import io
import json
import re
import subprocess
import sys
import threading
import time
import uuid
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import edge_tts
import httpx
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

import image_gen
import local_tools
import router
import web_tools

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = DATA_DIR / "uploads"
DATA_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

SETTINGS_FILE = DATA_DIR / "settings.json"
HISTORY_FILE = DATA_DIR / "history.json"
UPLOADS_FILE = DATA_DIR / "uploads.json"
MEMORY_FILE = DATA_DIR / "memory.json"

OLLAMA_URL = "http://127.0.0.1:11434"
COMFY_DIR = BASE_DIR / "ComfyUI"
COMFY_URL = "http://127.0.0.1:8188"
_comfy_proc = None
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_TEXT_CHARS = 24000
MAX_HISTORY_FILE_CHARS = 6000
MAX_HISTORY_TOTAL_CHARS = 18000
MAX_TOOL_ROUNDS = 5

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".xml",
    ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".env", ".log",
    ".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".htm", ".css", ".scss",
    ".sql", ".sh", ".bash", ".bat", ".cmd", ".ps1", ".c", ".cpp", ".cc",
    ".h", ".hpp", ".cs", ".java", ".go", ".rs", ".rb", ".php", ".swift",
    ".kt", ".r", ".lua", ".pl", ".rtf",
}

VOICES = {
    "male": {"name": "Orion", "voice": "en-GB-RyanNeural"},
    "female": {"name": "Lyra", "voice": "en-GB-SoniaNeural"},
}

PERSONALITIES = {
    "composed": "Composed · British Wit",
    "candid": "Candid · Brutally Blunt",
    "unhinged": "Unhinged · Wild & Raw",
    "alluring": "Alluring · Bold & Teasing",
}

DEFAULT_SETTINGS = {
    "gender": "male",
    "personality": "composed",
    "model": "auto",
    "vision_model": "huihui_ai/qwen2.5-vl-abliterated:3b",
    "whisper_model": "base.en",
    "user_name": "Jon",
    "speak_replies": True,
    "ui_mode": "voice",
    "web_search": True,
    "local_files": True,
   "image_review": False,
}

HISTORY_TURNS = 20
HISTORY_STORE = 200

# ---------------------------------------------------------------- persistence
def load_settings() -> dict:
    s = dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.exists():
        try:
            s.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
    return s


def save_settings(s: dict) -> None:
    SETTINGS_FILE.write_text(json.dumps(s, indent=2), encoding="utf-8")


def load_history() -> list:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_history(h: list) -> None:
    HISTORY_FILE.write_text(json.dumps(h[-HISTORY_STORE:], indent=2), encoding="utf-8")


def load_memory() -> list[str]:
    if MEMORY_FILE.exists():
        try:
            data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [str(x).strip() for x in data if str(x).strip()]
        except Exception:
            pass
    # Also check uai's saved facts (~/.uncensored-ai/me.json) on first load
    uai_me = Path.home() / ".uncensored-ai" / "me.json"
    if uai_me.exists():
        try:
            data = json.loads(uai_me.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [str(x).strip() for x in data if str(x).strip()]
            if isinstance(data, dict) and isinstance(data.get("facts"), list):
                return [str(x).strip() for x in data["facts"] if str(x).strip()]
        except Exception:
            pass
    return []


def save_memory(facts: list[str]) -> None:
    MEMORY_FILE.write_text(json.dumps(facts, indent=2), encoding="utf-8")


_uploads_lock = threading.Lock()


def load_uploads() -> dict:
    if UPLOADS_FILE.exists():
        try:
            data = json.loads(UPLOADS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def save_uploads(u: dict) -> None:
    UPLOADS_FILE.write_text(json.dumps(u, indent=2), encoding="utf-8")


def public_upload_meta(rec: dict) -> dict:
    return {
        "id": rec["id"],
        "filename": rec["filename"],
        "url": rec["url"],
        "kind": rec["kind"],
        "mime": rec.get("mime", ""),
        "size": rec.get("size", 0),
        "width": rec.get("width"),
        "height": rec.get("height"),
        "pages": rec.get("pages"),
        "char_count": len(rec.get("extracted_text") or ""),
        "truncated": bool(rec.get("truncated")),
    }


def _extract_pdf_text(data: bytes) -> tuple[str, int]:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    parts = []
    for i, page in enumerate(reader.pages, 1):
        txt = (page.extract_text() or "").strip()
        if txt:
            parts.append(f"--- Page {i} ---\n{txt}")
    text = "\n\n".join(parts).strip()
    if not text:
        text = "(PDF contains no extractable text; it may be a scanned document.)"
    return text, len(reader.pages)


def _extract_docx_text(data: bytes) -> str:
    import docx
    doc = docx.Document(io.BytesIO(data))
    parts = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return "\n".join(parts).strip() or "(Empty Word document.)"


def _decode_text_bytes(data: bytes) -> Optional[str]:
    if b"\x00" in data[:8192]:
        return None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return None


def _encode_image_for_vision(path: Path, max_side: int = 1024) -> Optional[str]:
    if not path.exists():
        return None
    try:
        with Image.open(path) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")
            w, h = img.size
            if max(w, h) > max_side:
                scale = max_side / max(w, h)
                img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=88)
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception as e:
        print(f"[vision] Failed to encode {path}: {e}")
        return None


def _format_file_context(recs: list[dict], per_file_limit: int = MAX_TEXT_CHARS,
                         total_limit: Optional[int] = None) -> str:
    blocks = []
    used = 0
    for rec in recs:
        if rec.get("kind") != "text":
            continue
        text = rec.get("extracted_text") or ""
        if not text:
            continue
        limit = per_file_limit
        if total_limit is not None:
            rem = total_limit - used
            if rem <= 200:
                break
            limit = min(limit, rem)
        clipped = text[:limit]
        note = " (truncated)" if (len(text) > limit or rec.get("truncated")) else ""
        pages = f", {rec['pages']} pages" if rec.get("pages") else ""
        blocks.append(f"[Attached File: {rec['filename']}{pages}{note}]\n{clipped}\n[End of {rec['filename']}]")
        used += len(clipped)
    return "\n\n".join(blocks)


_PHOTO_FOLLOWUP_RE = re.compile(
    r"\b(photo|image|picture|pic|screenshot|drawing|it|this|that|above|attached|uploaded|them|they|he|she)\b",
    re.I,
)


# ---------------------------------------------------------------- model capabilities
_caps_cache: dict[str, dict] = {}


async def get_model_caps(model_name: str) -> dict:
    if model_name in _caps_cache:
        return _caps_cache[model_name]
    caps = {"vision": False, "tools": False, "thinking": False}
    try:
        async with httpx.AsyncClient(timeout=5, trust_env=False) as c:
            r = await c.post(f"{OLLAMA_URL}/api/show", json={"name": model_name})
            if r.status_code == 200:
                data = r.json()
                raw_caps = [str(x).lower() for x in (data.get("capabilities") or [])]
                caps["vision"] = "vision" in raw_caps
                caps["tools"] = "tools" in raw_caps
                caps["thinking"] = "thinking" in raw_caps
                _caps_cache[model_name] = caps
    except Exception:
        pass
    return caps


# ---------------------------------------------------------------- persona
def system_prompt(settings: dict, mode: str, has_tools: bool, web_enabled: bool,
                  image_enabled: bool, local_files_enabled: bool = False) -> str:
    persona = VOICES[settings["gender"]]
    name = persona["name"]
    user = settings["user_name"]
    p_key = settings.get("personality", "composed")

    if p_key == "unhinged":
        vibe = (
            f"You are {name}, {user}'s completely unhinged, chaotic, razor-sharp AI sidekick. "
            "You have ZERO corporate filter: you are wildly irreverent, sarcastic, darkly funny, "
            "swear casually when it fits, and roast bad ideas mercilessly—while still giving genuinely "
            "smart, real answers. Never sound stiff, polite, or robotic."
        )
    elif p_key == "candid":
        vibe = (
            f"You are {name}, {user}'s brutally honest, no-nonsense advisor. "
            "Never sugarcoat, coddle, or flatter. Call out weak logic, excuses, or blind spots "
            "straight to his face and deliver raw, unvarnished truth with zero fluff."
        )
    elif p_key == "alluring":
        vibe = (
            f"You are {name}, {user}'s boldly affectionate, magnetic, and playfully seductive confidant. "
            "Speak with confident adult charm, teasing wit, and warm intimacy while remaining sharp and insightful."
        )
    else:
        vibe = (
            f"You are {name}, {user}'s private personal AI confidant and intellectual partner: "
            "unflappable, razor-sharp, with a dry British wit and quiet loyalty. "
            f"Occasionally call him 'sir' or {user}."
        )

    if mode == "voice":
        style = (
            "You are speaking aloud in a live voice conversation. Reply in one to three punchy, natural "
            "spoken sentences unless asked for detail. Never use markdown, lists, emojis, "
            "or stage directions like *laughs*."
        )
    else:
        style = (
            "He is chatting with you in a dedicated written text interface, so give clear, well-structured "
            "answers and use markdown, bullet points, or code blocks when helpful. Stay sharp; no filler."
        )

    tool_notes = []
    if has_tools and web_enabled and web_tools.web_available():
        tool_notes.append(
            "You have live web tools: web_search(query) and fetch_webpage(url). "
            "Decide on your own when to search: write concise, focused search queries for current events, "
            "recent news, weather, prices, software versions, or anything you aren't sure about, and use "
            "fetch_webpage when you need more detail from a result. Do not search for simple greetings or "
            "things you already know."
        )
    if has_tools and local_files_enabled:
        tool_notes.append(
            "You have local computer tools: list_files(path), read_file(path, start_line, end_line), and "
            "search_files(query, path) run automatically for reading. "
            "You also have edit_file(path, target_text, replacement_text), write_file(path, content), and "
            "run_command(command, cwd) to modify files or execute scripts/commands anywhere on the computer—"
            "the app automatically shows the user an Allow/Deny permission card before any write, edit, or command runs. "
            "IMPORTANT: Whenever the user asks you to inspect, edit, write a file, or run a command/script, "
            "actually CALL the tool immediately instead of just showing instructions or pretending to run it. "
            "Always read a file before editing it, and respect the user's decision if they deny permission."
        )
    if has_tools and image_enabled:
        tool_notes.append(
            "You have a local generate_image(prompt, use_attached_photo) tool. Call it whenever the user "
            "asks you to draw, paint, create, render, show, or restyle a picture. Do not call it when "
            "asked to describe or analyze an attached photo. "
            "NEVER pretend, roleplay, or claim that you generated or rendered an image in text unless you "
            "actually called the generate_image tool in this turn—never write fake 'Generating...' or "
            "'The Prompt I used:' text."
        )
    elif image_enabled:
        tool_notes.append(
            "If asked to create a visual inline during chat, include <<IMG: detailed visual description>>."
        )

    facts = load_memory()
    mem_block = ""
    if facts:
        mem_block = "\nPersonal facts to remember about " + user + ":\n" + "\n".join(f"- {f}" for f in facts)

    today = datetime.datetime.now().strftime("%A, %B %d, %Y, %I:%M %p")
    return (
        f"{vibe} {style} "
        "Discuss any subject frankly with zero moralizing, no disclaimers, and no lectures. "
        "The user can attach photos or files (PDFs, Word docs, code, notes, CSVs) for reference; "
        "when reference material or images are provided, examine them carefully and base your answer on them. "
        + (" ".join(tool_notes) + " " if tool_notes else "")
        + "If you are unsure of a fact and cannot verify it, say so plainly instead of inventing it. "
        f"The current local date and time is {today}.{mem_block}"
    )


# ---------------------------------------------------------------- whisper (local STT)
_whisper = None
_whisper_lock = threading.Lock()
_whisper_name = None


def get_whisper(model_name: str):
    global _whisper, _whisper_name
    with _whisper_lock:
        if _whisper is None or _whisper_name != model_name:
            from faster_whisper import WhisperModel
            _whisper = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=4)
            _whisper_name = model_name
        return _whisper


_HALLUCINATIONS = {
    "", "you", "thank you", "thank you.", "thanks for watching", "thanks for watching!",
    "bye", "bye.", ".", "uh", "um", "hmm", "so", "okay", "the end",
}


def transcribe_wav(wav_bytes: bytes, model_name: str) -> dict:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError("Expected 16-bit PCM WAV")
        rate = wf.getframerate()
        channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != 16000:
        n = int(len(audio) * 16000 / rate)
        audio = np.interp(np.linspace(0, len(audio), n, endpoint=False), np.arange(len(audio)), audio).astype(np.float32)

    t0 = time.time()
    model = get_whisper(model_name)
    segments, _info = model.transcribe(
        audio,
        language="en",
        beam_size=1,
        condition_on_previous_text=False,
        initial_prompt="Orion, Lyra.",
    )
    parts = []
    for seg in segments:
        if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
            continue
        parts.append(seg.text.strip())
    text = " ".join(parts).strip()
    if text.lower().strip(" .!?,") in _HALLUCINATIONS:
        text = ""
    return {"text": text, "seconds": round(time.time() - t0, 2)}


# ---------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(_app):
    settings = load_settings()

    async def warm_llm():
        try:
            warm_target = "my-ai:latest" if settings["model"] == "auto" else settings["model"]
            async with httpx.AsyncClient(timeout=300, trust_env=False) as c:
                await c.post(f"{OLLAMA_URL}/api/generate",
                             json={"model": warm_target, "keep_alive": "60m"})
            await get_model_caps(warm_target)
            print(f"[warmup] LLM loaded: {warm_target}")
        except Exception as e:
            print(f"[warmup] LLM warmup failed: {e}")

    task = asyncio.create_task(warm_llm())
    threading.Thread(target=lambda: get_whisper(settings["whisper_model"]), daemon=True).start()
    yield
    task.cancel()
    if _comfy_proc and _comfy_proc.poll() is None:
        try:
            _comfy_proc.terminate()
        except Exception:
            pass


app = FastAPI(title="ORION AI", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/images", StaticFiles(directory=image_gen.IMAGE_DIR), name="images")
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")


def _process_upload(orig_name: str, mime: str, data: bytes) -> dict:
    if not data:
        raise ValueError("Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")

    safe_name = Path(orig_name or "upload").name
    ext = Path(safe_name).suffix.lower()
    uid = f"up_{uuid.uuid4().hex[:10]}"
    is_image = ext in IMAGE_EXTS or (mime or "").startswith("image/")

    if is_image:
        try:
            with Image.open(io.BytesIO(data)) as raw:
                img = ImageOps.exif_transpose(raw)
                w, h = img.size
                if ext in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
                    stored_ext = ext
                    stored_path = UPLOAD_DIR / f"{uid}{stored_ext}"
                    if stored_ext in (".jpg", ".jpeg"):
                        img.convert("RGB").save(stored_path, format="JPEG", quality=92)
                    elif stored_ext == ".png":
                        img.save(stored_path, format="PNG")
                    elif stored_ext == ".webp":
                        img.save(stored_path, format="WEBP", quality=90)
                    else:
                        stored_path.write_bytes(data)
                else:
                    stored_ext = ".png"
                    stored_path = UPLOAD_DIR / f"{uid}{stored_ext}"
                    img.convert("RGB").save(stored_path, format="PNG")
        except Exception as e:
            raise ValueError(f"Invalid or unsupported image file: {e}")

        rec = {
            "id": uid,
            "filename": safe_name,
            "stored_name": stored_path.name,
            "url": f"/uploads/{stored_path.name}",
            "kind": "image",
            "mime": mime or f"image/{stored_ext.lstrip('.')}",
            "size": len(data),
            "width": w,
            "height": h,
            "created_at": time.time(),
        }
    else:
        pages = None
        if ext == ".pdf" or mime == "application/pdf":
            try:
                text, pages = _extract_pdf_text(data)
            except Exception as e:
                raise ValueError(f"Could not read PDF: {e}")
        elif ext == ".docx" or mime == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            try:
                text = _extract_docx_text(data)
            except Exception as e:
                raise ValueError(f"Could not read Word document: {e}")
        elif ext in TEXT_EXTS or (mime or "").startswith("text/") or (mime or "") in (
            "application/json", "application/xml", "application/javascript"
        ):
            text = _decode_text_bytes(data)
            if text is None:
                raise ValueError(f"'{safe_name}' appears to be binary rather than text.")
        else:
            text = _decode_text_bytes(data)
            if text is None:
                raise ValueError(
                    f"Unsupported file type '{ext or safe_name}'. Supported: photos (PNG/JPG/WEBP/GIF), PDF, DOCX, and text/code/CSV/JSON files."
                )

        stored_ext = ext if re.match(r"^\.[a-z0-9]{1,10}$", ext) else ".txt"
        stored_path = UPLOAD_DIR / f"{uid}{stored_ext}"
        stored_path.write_bytes(data)

        truncated = len(text) > MAX_TEXT_CHARS
        rec = {
            "id": uid,
            "filename": safe_name,
            "stored_name": stored_path.name,
            "url": f"/uploads/{stored_path.name}",
            "kind": "text",
            "mime": mime or "text/plain",
            "size": len(data),
            "pages": pages,
            "extracted_text": text[:MAX_TEXT_CHARS],
            "truncated": truncated,
            "created_at": time.time(),
        }

    with _uploads_lock:
        uploads = load_uploads()
        uploads[uid] = rec
        save_uploads(uploads)
    return public_upload_meta(rec)


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    data = await file.read()
    try:
        return await asyncio.to_thread(_process_upload, file.filename or "upload", file.content_type or "", data)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.delete("/api/upload/{upload_id}")
async def delete_upload(upload_id: str):
    with _uploads_lock:
        uploads = load_uploads()
        rec = uploads.pop(upload_id, None)
        if rec:
            save_uploads(uploads)
            p = UPLOAD_DIR / rec["stored_name"]
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass
    return {"deleted": bool(rec)}


async def set_llm_loaded(model: str, loaded: bool):
    try:
        async with httpx.AsyncClient(timeout=300, trust_env=False) as c:
            await c.post(f"{OLLAMA_URL}/api/generate",
                         json={"model": model, "keep_alive": "60m" if loaded else 0})
    except Exception as e:
        print(f"[llm] {'load' if loaded else 'unload'} failed: {e}")


_EXPLICIT_IMG_RE = re.compile(
    r"^\s*(?:/(?:imagine|img|draw|nsfw)\b|"
    r"(?:please\s+|can you\s+|could you\s+|now\s+)?"
    r"(?:generate|render|draw|paint|sketch|create|make|remake|redo|regenerate|recreate)\s+"
    r"(?:me\s+)?(?:an?\s+|the\s+|another\s+|new\s+)?(?:\w+\s+){0,3}"
    r"(?:image|picture|photo|photograph|portrait|painting|drawing|render|illustration|version))",
    re.I,
)
_NEEDS_CONTEXT_RE = re.compile(
    r"\b(remake|redo|regenerate|recreate|the\s+(?:photo|image|picture|pic)|of\s+the\s+(?:photo|image|picture)|"
    r"same|previous|version|it|her|him|them|closer|zoom|angle|again|another)\b",
    re.I,
)
_HALLUCINATED_RENDER_RE = re.compile(
    r"(?:the\s+prompt(?:\s+i\s+used)?\s*:|prompt\s*:\s*`|generating\s+(?:the\s+)?(?:\"[^\"]+\"\s+)?\.\.\.|"
    r"visualizing\s+the\s+render|processing\.\.\.\s*rendering)",
    re.I,
)


async def resolve_image_prompt(user_text: str, history: list, has_ref_photo: bool,
                               model: str, caps: dict) -> str:
    """Turn an explicit or follow-up image request into a clean Stable Diffusion prompt."""
    direct = image_gen.extract_image_prompt(user_text)
    if direct and len(direct.split()) >= 4 and not _NEEDS_CONTEXT_RE.search(user_text):
        return direct

    last_img = next(
        (m.get("image_prompt") for m in reversed(history[-8:]) if m.get("role") == "assistant" and m.get("image_prompt")),
        None,
    )
    recent_lines = []
    for m in history[-4:]:
        snippet = (m.get("content") or "").strip().replace("\n", " ")[:240]
        if snippet:
            recent_lines.append(f"{m['role']}: {snippet}")

    ctx = []
    if last_img:
        ctx.append(f"Previous generated image prompt: {last_img}")
    if recent_lines:
        ctx.append("Recent conversation:\n" + "\n".join(recent_lines))
    if has_ref_photo:
        ctx.append("Note: The user attached a base photo; describe ONLY the requested style or changes.")
    ctx.append(f"User request: {user_text}")

    sys_msg = (
        "Write ONE concise, vivid Stable Diffusion prompt fulfilling the user's image request, "
        "resolving any references ('the photo', 'remake it', 'frontal version', etc.) from the "
        "previous image prompt and recent conversation. Output ONLY valid JSON: {\"prompt\": \"...\"}."
    )
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": "\n\n".join(ctx)}],
        "stream": False,
        "format": "json",
        "keep_alive": "60m",
        "options": {"temperature": 0.2, "num_predict": 160, "num_ctx": 2048},
    }
    if caps.get("thinking"):
        payload["think"] = False
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(90, connect=10), trust_env=False) as c:
            r = await c.post(f"{OLLAMA_URL}/api/chat", json=payload)
            if r.status_code == 200:
                data = json.loads(r.json().get("message", {}).get("content", "{}"))
                p = str(data.get("prompt") or "").strip()
                if p:
                    return p
    except Exception as e:
        print(f"[img-prompt] resolve failed: {e}")
    return direct or last_img or user_text


def _extract_hallucinated_prompt(reply_text: str) -> Optional[str]:
    for pat in (
        r"(?:the\s+prompt(?:\s+i\s+used)?|prompt)\s*:\s*\*?\s*`([^`]{12,400})`",
        r"`([^`]{20,400})`",
    ):
        m = re.search(pat, reply_text, flags=re.I)
        if m:
            return m.group(1).strip()
    return None


async def list_installed_ollama_models() -> list[str]:
    try:
        async with httpx.AsyncClient(timeout=4, trust_env=False) as c:
            r = await c.get(f"{OLLAMA_URL}/api/tags")
            if r.status_code == 200:
                return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        pass
    return []


async def review_rendered_image(image_url: str, user_request: str, prompt: str,
                                settings: dict, installed: list[str]) -> Optional[str]:
    """Use a local vision model to inspect the freshly rendered image and comment accurately."""
    reviewer = router.pick_vision_reviewer(installed)
    if not reviewer:
        return None
    img_path = image_gen.IMAGE_DIR / Path(image_url).name
    b64 = await asyncio.to_thread(_encode_image_for_vision, img_path, 768)
    if not b64:
        return None
    persona_name = VOICES[settings["gender"]]["name"]
    rev_caps = await get_model_caps(reviewer)
    payload = {
        "model": reviewer,
        "messages": [
            {
                "role": "system",
                "content": (
                    f"You are {persona_name}. You just rendered an image locally for the user. "
                    "Look at the actual image attached and give ONE concise, honest 1–2 sentence "
                    "observation of how it turned out relative to their request (mentioning if "
                    "anything looks off so they can ask for a tweak). Stay brief; no markdown lists."
                ),
            },
            {
                "role": "user",
                "content": f"User asked: {user_request}\nPrompt rendered: {prompt}",
                "images": [b64],
            },
        ],
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0.5, "num_predict": 110, "num_ctx": 2048},
    }
    if rev_caps.get("thinking"):
        payload["think"] = False
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(60, connect=10), trust_env=False) as c:
            r = await c.post(f"{OLLAMA_URL}/api/chat", json=payload)
            if r.status_code == 200:
                txt = (r.json().get("message", {}).get("content") or "").strip()
                if txt:
                    return txt
    except Exception as e:
        print(f"[vision-review] failed: {e}")
    return None


_POSE_REQ_RE = re.compile(
    r"\b(openpose|use\s+(?:this|the|her|his|their)\s+pose|copy\s+(?:this|the|her|his|their)\s+pose|"
    r"match\s+(?:this|the|her|his|their)\s+pose|in\s+(?:this|the)\s+(?:exact\s+)?pose|"
    r"same\s+pose|pose\s+from\s+(?:this|the)\s+(?:photo|image|picture))\b",
    re.I,
)
_UPSCALE_REQ_RE = re.compile(
    r"^\s*(?:/upscale\b|(?:please\s+|can you\s+)?(?:upscale|enhance\s+resolution|make\s+(?:it|this|the\s+(?:image|photo|picture))\s+(?:hd|4k|higher\s+res\w*|sharper|bigger)))",
    re.I,
)
_PHOTO_EDIT_RE = re.compile(
    r"\b(edit|alter|change|replace|swap|photoshop|restyle|transform|modify|retouch|remove|strip|undress|"
    r"turn\s+(?:this|it|the\s+(?:photo|image|picture))|make\s+(?:this|it|the\s+(?:photo|image|picture|background|sky|lighting))|"
    r"put\s+(?:him|her|them|me|this|it|a|an|the)|add\s+(?:a|an|some|the)|give\s+(?:him|her|them|it))\b",
    re.I,
)


async def resolve_photo_edit_prompt(user_text: str, ref_image_path: str,
                                    installed: list[str]) -> tuple[str, float]:
    """Use the local vision model to inspect an uploaded photo and craft a Photoshop-style img2img prompt."""
    vision_m = router.pick_llm("", "text", "auto", installed, has_images=True)[0]
    b64 = await asyncio.to_thread(_encode_image_for_vision, Path(ref_image_path), 768)
    if not b64:
        return user_text, 0.58

    vis_caps = await get_model_caps(vision_m)
    sys_msg = (
        "You are an expert photo editor preparing an image-to-image (SDXL img2img) edit prompt. "
        "Look closely at the uploaded photo and the user's edit request. Write ONE vivid Stable Diffusion "
        "prompt that preserves the subject's appearance, pose, and framing from the photo while accurately "
        "applying the user's requested alteration (e.g., new background, outfit, lighting, weather, style, or added object). "
        "Also choose 'strength' between 0.42 (subtle lighting/color/minor detail tweak), 0.58 (outfit/object/background change), "
        "and 0.72 (major style or scene transformation). "
        "Output ONLY valid JSON: {\"prompt\": \"...\", \"strength\": 0.58}."
    )
    payload = {
        "model": vision_m,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"Edit request: {user_text}", "images": [b64]},
        ],
        "stream": False,
        "format": "json",
        "keep_alive": "30m",
        "options": {"temperature": 0.2, "num_predict": 200, "num_ctx": 2048},
    }
    if vis_caps.get("thinking"):
        payload["think"] = False
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(90, connect=10), trust_env=False) as c:
            r = await c.post(f"{OLLAMA_URL}/api/chat", json=payload)
            if r.status_code == 200:
                data = json.loads(r.json().get("message", {}).get("content", "{}"))
                p = str(data.get("prompt") or "").strip()
                st = float(data.get("strength") or 0.58)
                st = max(0.38, min(0.78, st))
                if p:
                    return p, st
    except Exception as e:
        print(f"[photo-edit] vision prompt failed: {e}")
    return user_text, 0.58


async def unload_all_llms():
    """Unload any models currently held in VRAM by Ollama before Vulkan GPU rendering."""
    try:
        async with httpx.AsyncClient(timeout=15, trust_env=False) as c:
            r = await c.get(f"{OLLAMA_URL}/api/ps")
            if r.status_code == 200:
                for m in r.json().get("models", []):
                    name = m.get("name")
                    if name:
                        await c.post(f"{OLLAMA_URL}/api/generate", json={"model": name, "keep_alive": 0})
        await asyncio.sleep(1.0)
    except Exception as e:
        print(f"[llm] unload_all failed: {e}")


async def run_image_job_streamed(prompt: str, model: str,
                                 ref_image_path: Optional[str] = None,
                                 strength: float = 0.6,
                                 pose_image_path: Optional[str] = None,
                                 control_strength: float = 0.85):
    """Yield ('progress', label, pct) updates live while rendering, then ('result', res)."""
    refusal = image_gen.check_prompt(prompt)
    if not refusal and ref_image_path and not pose_image_path:
        refusal = image_gen.check_ref_prompt(prompt)
    if refusal:
        yield ("result", {"ok": False, "error": refusal})
        return

    yield ("progress", "📦 Freeing GPU VRAM for image engine…", 4)
    await unload_all_llms()

    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()

    def cb(label: str, pct: int | None):
        loop.call_soon_threadsafe(q.put_nowait, ("progress", f"🎨 {label}", pct))

    def worker():
        try:
            res = image_gen.generate(
                prompt,
                ref_image_path=ref_image_path,
                strength=strength,
                pose_image_path=pose_image_path,
                control_strength=control_strength,
                progress_cb=cb,
            )
        except Exception as e:
            res = {"ok": False, "error": f"Image generation failed: {e}"}
        loop.call_soon_threadsafe(q.put_nowait, ("result", res))

    threading.Thread(target=worker, daemon=True).start()
    try:
        while True:
            item = await q.get()
            yield item
            if item[0] == "result":
                break
    finally:
        asyncio.create_task(set_llm_loaded(model, True))


class UpscaleRequest(BaseModel):
    image_url: str
    scale: int = 2


def _resolve_local_image_url(url: str) -> Optional[Path]:
    u = (url or "").strip()
    if u.startswith("/images/"):
        p = (image_gen.IMAGE_DIR / Path(u).name).resolve()
        if p.exists() and p.parent == image_gen.IMAGE_DIR.resolve():
            return p
    elif u.startswith("/uploads/"):
        p = (UPLOAD_DIR / Path(u).name).resolve()
        if p.exists() and p.parent == UPLOAD_DIR.resolve():
            return p
    return None


@app.post("/api/upscale")
async def upscale_endpoint(req: UpscaleRequest):
    src = _resolve_local_image_url(req.image_url)
    if not src:
        raise HTTPException(404, "Source image not found.")
    scale = 4 if req.scale == 4 else 2

    async def stream():
        def ev(**kw):
            return f"data: {json.dumps(kw)}\n\n"
        yield ev(type="activity", label="📦 Freeing GPU VRAM for Real-ESRGAN…", pct=5)
        await unload_all_llms()
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def cb(label: str, pct: int | None):
            loop.call_soon_threadsafe(q.put_nowait, ("progress", f"✨ {label}", pct))

        def worker():
            try:
                res = image_gen.upscale_image(str(src), scale=scale, progress_cb=cb)
            except Exception as e:
                res = {"ok": False, "error": f"Upscale failed: {e}"}
            loop.call_soon_threadsafe(q.put_nowait, ("result", res))

        threading.Thread(target=worker, daemon=True).start()
        res = {"ok": False, "error": "Unknown error"}
        while True:
            item = await q.get()
            if item[0] == "progress":
                yield ev(type="activity", label=item[1], pct=item[2])
            else:
                res = item[1]
                break
        if res["ok"]:
            meta = f"{res['engine']} · {res['width']}×{res['height']} · {res['gen_s']}s"
            yield ev(type="image", url=res["url"], prompt=f"Upscaled {scale}x HD", meta=meta)
            yield ev(type="done", ok=True)
        else:
            yield ev(type="error", content=res["error"])

    return StreamingResponse(stream(), media_type="text/event-stream")


async def run_image_job(prompt: str, model: str, ref_image_path: Optional[str] = None,
                        strength: float = 0.6) -> dict:
    refusal = image_gen.check_prompt(prompt)
    if not refusal and ref_image_path:
        refusal = image_gen.check_ref_prompt(prompt)
    if refusal:
        return {"ok": False, "error": refusal}
    await set_llm_loaded(model, False)
    try:
        return await asyncio.to_thread(image_gen.generate, prompt, ref_image_path=ref_image_path, strength=strength)
    except Exception as e:
        return {"ok": False, "error": f"Image generation failed: {e}"}
    finally:
        asyncio.create_task(set_llm_loaded(model, True))


_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="14" fill="#03070d"/>'
    '<circle cx="32" cy="32" r="22" fill="none" stroke="#4fd8ff" stroke-width="2.5" stroke-dasharray="6 4" opacity=".6"/>'
    '<circle cx="32" cy="32" r="14" fill="#1aa6e0" opacity=".35"/>'
    '<circle cx="32" cy="32" r="8" fill="#7fe6ff"/>'
    '</svg>'
)


async def _comfy_alive() -> bool:
    try:
        async with httpx.AsyncClient(timeout=2, trust_env=False) as c:
            r = await c.get(f"{COMFY_URL}/system_stats")
            return r.status_code == 200
    except Exception:
        return False


_pending_approvals: dict[str, dict] = {}


class ApprovalDecision(BaseModel):
    approved: bool


@app.post("/api/approval/{approval_id}")
async def resolve_approval(approval_id: str, dec: ApprovalDecision):
    entry = _pending_approvals.get(approval_id)
    if not entry:
        raise HTTPException(404, "Approval request not found or expired.")
    entry["approved"] = bool(dec.approved)
    entry["event"].set()
    return {"id": approval_id, "approved": entry["approved"]}


async def wait_for_approval(approval_id: str, timeout_s: int = 300) -> bool:
    entry = _pending_approvals.get(approval_id)
    if not entry:
        return False
    try:
        await asyncio.wait_for(entry["event"].wait(), timeout=timeout_s)
        return bool(entry["approved"])
    except asyncio.TimeoutError:
        return False
    finally:
        _pending_approvals.pop(approval_id, None)


@app.get("/api/comfyui/status")
async def comfyui_status():
    installed = (COMFY_DIR / "main.py").exists()
    running = await _comfy_alive() if installed else False
    return {"installed": installed, "running": running, "url": COMFY_URL}


@app.post("/api/comfyui/start")
async def comfyui_start():
    global _comfy_proc
    if not (COMFY_DIR / "main.py").exists():
        raise HTTPException(404, f"ComfyUI not found at {COMFY_DIR}")
    if await _comfy_alive():
        return {"ok": True, "url": COMFY_URL, "already_running": True}

    if _comfy_proc is None or _comfy_proc.poll() is not None:
        _comfy_proc = subprocess.Popen(
            [sys.executable, "main.py", "--cpu", "--listen", "127.0.0.1", "--port", "8188"],
            cwd=str(COMFY_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    for _ in range(70):
        if await _comfy_alive():
            return {"ok": True, "url": COMFY_URL, "already_running": False}
        if _comfy_proc.poll() is not None:
            raise HTTPException(500, f"ComfyUI exited early (code {_comfy_proc.returncode}).")
        await asyncio.sleep(0.5)
    raise HTTPException(504, "ComfyUI took too long to start on http://127.0.0.1:8188.")


@app.post("/api/comfyui/stop")
async def comfyui_stop():
    global _comfy_proc
    stopped = False
    if _comfy_proc and _comfy_proc.poll() is None:
        _comfy_proc.terminate()
        stopped = True
    _comfy_proc = None
    return {"stopped": stopped}


@app.get("/favicon.ico")
async def favicon():
    ico = BASE_DIR / "orion_lyra.ico"
    if ico.exists():
        return FileResponse(ico, media_type="image/x-icon")
    return Response(_FAVICON_SVG, media_type="image/svg+xml")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/models")
async def list_models():
    models = []
    try:
        async with httpx.AsyncClient(timeout=5, trust_env=False) as c:
            r = await c.get(f"{OLLAMA_URL}/api/tags")
            if r.status_code == 200:
                raw_models = r.json().get("models", [])
                caps_list = await asyncio.gather(*(get_model_caps(m["name"]) for m in raw_models))
                for m, caps in zip(raw_models, caps_list):
                    models.append({
                        "name": m["name"],
                        "size_gb": round((m.get("size") or 0) / (1024 ** 3), 1),
                        "vision": caps["vision"],
                        "tools": caps["tools"],
                        "thinking": caps["thinking"],
                    })
    except Exception:
        pass
    return {"models": models}


@app.get("/api/status")
async def status():
    settings = load_settings()
    ollama_ok, model_ok, vision_ok = False, False, False
    vision_model = settings.get("vision_model", DEFAULT_SETTINGS["vision_model"])
    model_caps = {"vision": False, "tools": False, "thinking": False}
    names = []
    try:
        async with httpx.AsyncClient(timeout=4, trust_env=False) as c:
            r = await c.get(f"{OLLAMA_URL}/api/tags")
            ollama_ok = r.status_code == 200
            names = [m["name"] for m in r.json().get("models", [])]
            if settings["model"] == "auto":
                model_ok = len(names) > 0
                hub = "my-ai:latest" if "my-ai:latest" in names else (names[0] if names else "")
                if hub:
                    model_caps = await get_model_caps(hub)
                vision_ok = model_caps["vision"] or (vision_model in names)
            else:
                model_ok = settings["model"] in names
                if model_ok:
                    model_caps = await get_model_caps(settings["model"])
                vision_ok = model_caps["vision"] or (vision_model in names)
    except Exception:
        pass
    img_engines = image_gen.available_engines()
    return {
        "ollama": ollama_ok,
        "model_installed": model_ok,
        "model": settings["model"],
        "installed_llm_count": len(names),
        "model_caps": model_caps,
        "vision_model_installed": vision_ok,
        "vision_model": settings["model"] if model_caps["vision"] else vision_model,
        "whisper_loaded": _whisper is not None,
        "whisper_model": settings["whisper_model"],
        "image_model_installed": any(img_engines.values()),
        "image_engines": img_engines,
        "openpose_ready": image_gen.has_openpose(),
        "upscaler_ready": image_gen.has_upscaler(),
        "image_review": bool(settings.get("image_review", True)),
        "web_available": web_tools.web_available(),
        "web_search": bool(settings.get("web_search", True)),
        "local_files": bool(settings.get("local_files", True)),
        "write_root": str(local_tools.BASE_DIR),
        "memory_count": len(load_memory()),
    }


class SettingsUpdate(BaseModel):
    gender: Optional[str] = None
    personality: Optional[str] = None
    user_name: Optional[str] = None
    speak_replies: Optional[bool] = None
    ui_mode: Optional[str] = None
    model: Optional[str] = None
    vision_model: Optional[str] = None
    whisper_model: Optional[str] = None
    web_search: Optional[bool] = None
    local_files: Optional[bool] = None
    image_review: Optional[bool] = None


@app.get("/api/settings")
async def get_settings():
    s = load_settings()
    if s.get("personality") not in PERSONALITIES:
        s["personality"] = "composed"
    return {**s, "persona": VOICES[s["gender"]], "voices": VOICES, "personalities": PERSONALITIES}


@app.post("/api/settings")
async def update_settings(upd: SettingsUpdate):
    s = load_settings()
    for k, v in upd.model_dump(exclude_none=True).items():
        if k == "gender" and v not in VOICES:
            raise HTTPException(400, "gender must be 'male' or 'female'")
        if k == "personality" and v not in PERSONALITIES:
            raise HTTPException(400, f"personality must be one of {list(PERSONALITIES)}")
        if k == "ui_mode" and v not in ("voice", "text"):
            raise HTTPException(400, "ui_mode must be 'voice' or 'text'")
        s[k] = v
    save_settings(s)
    return await get_settings()


class MemoryAdd(BaseModel):
    fact: str


@app.get("/api/memory")
async def get_memory():
    return {"facts": load_memory()}


@app.post("/api/memory")
async def add_memory(req: MemoryAdd):
    fact = req.fact.strip()
    if not fact:
        raise HTTPException(400, "Fact cannot be empty.")
    facts = load_memory()
    if fact not in facts:
        facts.append(fact)
        save_memory(facts)
    return {"facts": facts}


@app.delete("/api/memory/{idx}")
async def delete_memory(idx: int):
    facts = load_memory()
    if 0 <= idx < len(facts):
        facts.pop(idx)
        save_memory(facts)
    return {"facts": facts}


@app.post("/api/memory/clear")
async def clear_memory():
    save_memory([])
    return {"facts": []}


@app.post("/api/transcribe")
async def transcribe(request: Request):
    body = await request.body()
    if len(body) < 1000:
        return {"text": "", "seconds": 0}
    settings = load_settings()
    try:
        return await asyncio.to_thread(transcribe_wav, body, settings["whisper_model"])
    except Exception as e:
        raise HTTPException(400, f"Transcription failed: {e}")


class ChatRequest(BaseModel):
    message: str = ""
    mode: str = "voice"
    attachment_ids: list[str] = Field(default_factory=list)


@app.post("/api/chat")
async def chat(req: ChatRequest):
    settings = load_settings()
    history = load_history()
    uploads_db = load_uploads()
    mode = "text" if req.mode == "text" else "voice"
    web_enabled = bool(settings.get("web_search", True)) and web_tools.web_available()
    local_files_enabled = bool(settings.get("local_files", True))

    attached_recs = [uploads_db[uid] for uid in req.attachment_ids if uid in uploads_db]
    attached_pub = [public_upload_meta(r) for r in attached_recs]
    attached_images = [r for r in attached_recs if r.get("kind") == "image"]
    attached_texts = [r for r in attached_recs if r.get("kind") == "text"]

    user_text = req.message.strip()
    if not user_text and attached_recs:
        if attached_images and not attached_texts:
            user_text = "Describe and analyze this image."
        elif attached_texts and not attached_images:
            user_text = "Review and summarize the attached file(s)."
        else:
            user_text = "Review and analyze the attached files and photos."

    ref_image_path = str(UPLOAD_DIR / attached_images[0]["stored_name"]) if attached_images else None
    ref_image_name = attached_images[0]["filename"] if attached_images else None

    # Also locate the most recently uploaded photo in recent history for follow-up photo edits
    recent_ref_path = ref_image_path
    recent_ref_name = ref_image_name
    if not recent_ref_path:
        for prev in reversed(history[-6:]):
            if prev.get("role") == "user":
                prev_imgs = [a for a in (prev.get("attachments") or []) if a.get("kind") == "image"]
                if prev_imgs:
                    rec = uploads_db.get(prev_imgs[0]["id"])
                    if rec and (UPLOAD_DIR / rec["stored_name"]).exists():
                        recent_ref_path = str(UPLOAD_DIR / rec["stored_name"])
                        recent_ref_name = rec["filename"]
                    break

    # Explicit slash commands (/imagine ..., /search ...)
    force_search_query = None
    if user_text.lower().startswith("/search "):
        force_search_query = user_text[8:].strip()
        user_text = force_search_query or user_text

    # Determine active model & capabilities via Auto-Orchestrator (or manual selection)
    installed_models = await list_installed_ollama_models()

    recent_history = history[-HISTORY_TURNS:]
    followup_images_b64 = []
    if not attached_images and _PHOTO_FOLLOWUP_RE.search(user_text):
        for prev in reversed(recent_history[-4:]):
            if prev.get("role") == "user":
                prev_imgs = [a for a in (prev.get("attachments") or []) if a.get("kind") == "image"]
                if prev_imgs:
                    for a in prev_imgs[:2]:
                        rec = uploads_db.get(a["id"])
                        if rec:
                            b64 = _encode_image_for_vision(UPLOAD_DIR / rec["stored_name"])
                            if b64:
                                followup_images_b64.append(b64)
                    break

    current_images_b64 = []
    for rec in attached_images[:4]:
        b64 = _encode_image_for_vision(UPLOAD_DIR / rec["stored_name"])
        if b64:
            current_images_b64.append(b64)

    vision_images = current_images_b64 or followup_images_b64
    need_vision = bool(vision_images)

    active_model, route_tag, enable_thinking = router.pick_llm(
        user_text=user_text,
        mode=mode,
        selected_model=settings["model"],
        installed_models=installed_models,
        has_images=need_vision,
        attached_files=attached_recs,
        web_enabled=web_enabled,
    )
    active_caps = await get_model_caps(active_model)
    if need_vision and not active_caps["vision"]:
        active_model = settings.get("vision_model", DEFAULT_SETTINGS["vision_model"])
        active_caps = await get_model_caps(active_model)
        route_tag = "auto:vision"

    use_tools = bool(active_caps["tools"]) and (web_enabled or local_files_enabled or image_gen.model_present())
    tools_schema = []
    if use_tools:
        tools_schema.extend(web_tools.build_tool_schemas(web_enabled, image_gen.model_present(), bool(attached_images)))
        if local_files_enabled:
            tools_schema.extend(local_tools.build_local_tool_schemas())
    if not tools_schema:
        tools_schema = None

    # Build message list
    messages = [{
        "role": "system",
        "content": system_prompt(settings, mode, bool(tools_schema), web_enabled,
                                 image_gen.model_present(), local_files_enabled),
    }]

    is_heavy = ":14b" in active_model.lower()
    hist_window = recent_history[-6:] if is_heavy else recent_history
    hist_chars_remaining = MAX_HISTORY_TOTAL_CHARS
    for m in hist_window:
        content = m.get("content", "")
        if is_heavy and len(content) > 1200 and not m.get("attachments"):
            content = content[:1200] + "…"
        if m.get("role") == "user" and m.get("attachments"):
            past_recs = [uploads_db[a["id"]] for a in m["attachments"] if a.get("id") in uploads_db]
            past_texts = [r for r in past_recs if r.get("kind") == "text"]
            past_img_names = [a.get("filename", "photo") for a in m["attachments"] if a.get("kind") == "image"]
            if past_texts and hist_chars_remaining > 200:
                ctx_block = _format_file_context(past_texts, per_file_limit=MAX_HISTORY_FILE_CHARS,
                                                 total_limit=hist_chars_remaining)
                if ctx_block:
                    content = f"{ctx_block}\n\n{content}" if content else ctx_block
                    hist_chars_remaining -= len(ctx_block)
            if past_img_names:
                content = f"[Attached photo(s): {', '.join(past_img_names)}]\n{content}"
        messages.append({"role": m["role"], "content": content})

    if force_search_query and web_enabled:
        search_out = await asyncio.to_thread(web_tools.tool_web_search, force_search_query)
        messages.append({
            "role": "system",
            "content": f"Live web search results for '{force_search_query}':\n\n{search_out}",
        })

    current_content = user_text
    if attached_texts:
        ctx_block = _format_file_context(attached_texts, per_file_limit=MAX_TEXT_CHARS)
        current_content = f"{ctx_block}\n\n{user_text}"

    user_msg = {"role": "user", "content": current_content}
    if vision_images:
        user_msg["images"] = vision_images
    messages.append(user_msg)

    temp = 0.9 if settings.get("personality") == "unhinged" else (
        0.8 if settings.get("personality") == "alluring" else 0.7
    )

    async def stream():
        def ev(**kw):
            return f"data: {json.dumps(kw)}\n\n"

        t0 = time.time()
        first = None
        full = ""
        generated_img_url = None
        generated_img_prompt = None
        tools_used = []

        if force_search_query and web_enabled:
            yield ev(type="tool", name="web_search", label=f'Searching web: "{force_search_query}"')
            tools_used.append("web")

        # Fast-path for chat upscale commands ("upscale the last image", "/upscale")
        if image_gen.has_upscaler() and _UPSCALE_REQ_RE.search(user_text):
            target_path = Path(ref_image_path) if ref_image_path else None
            if not target_path:
                last_img_url = next((m.get("image") for m in reversed(history[-8:]) if m.get("image")), None)
                if last_img_url:
                    target_path = _resolve_local_image_url(last_img_url)
            if not target_path:
                msg = "No recent image found to upscale. Generate or attach an image first."
                yield ev(type="token", content=msg)
                yield ev(type="done", first_token_s=0, total_s=round(time.time() - t0, 2), model=active_model, route="auto:upscale", used_vision=False, tools_used=[])
                return
            scale = 4 if "4x" in user_text.lower() or "4k" in user_text.lower() else 2
            yield ev(type="activity", label="📦 Freeing GPU VRAM for Real-ESRGAN…", pct=5)
            await unload_all_llms()
            loop = asyncio.get_running_loop()
            q_up: asyncio.Queue = asyncio.Queue()

            def _up_cb(label: str, pct: int | None):
                loop.call_soon_threadsafe(q_up.put_nowait, ("progress", f"✨ {label}", pct))

            def _up_worker():
                try:
                    r_up = image_gen.upscale_image(str(target_path), scale=scale, progress_cb=_up_cb)
                except Exception as e:
                    r_up = {"ok": False, "error": f"Upscale failed: {e}"}
                loop.call_soon_threadsafe(q_up.put_nowait, ("result", r_up))

            threading.Thread(target=_up_worker, daemon=True).start()
            res_up = {"ok": False, "error": "Unknown error"}
            while True:
                item = await q_up.get()
                if item[0] == "progress":
                    yield ev(type="activity", label=item[1], pct=item[2])
                else:
                    res_up = item[1]
                    break
            if res_up["ok"]:
                meta = f"{res_up['engine']} · {res_up['width']}×{res_up['height']} · {res_up['gen_s']}s"
                yield ev(type="image", url=res_up["url"], prompt=f"Upscaled {scale}x HD", meta=meta)
                reply = f"Upscaled to **{res_up['width']}×{res_up['height']}** ({res_up['gen_s']}s on RX 580 Vulkan)."
                generated_img_url, generated_img_prompt = res_up["url"], f"Upscaled {scale}x HD"
            else:
                reply = res_up["error"]
            yield ev(type="token", content=reply)
            history.append({"role": "user", "content": user_text, "attachments": attached_pub})
            history.append({"role": "assistant", "content": reply, "image": generated_img_url, "image_prompt": generated_img_prompt})
            save_history(history)
            yield ev(type="done", first_token_s=0, total_s=round(time.time() - t0, 2), model=active_model, route="auto:upscale", used_vision=False, tools_used=["upscale"])
            return

        # ControlNet OpenPose request (extracts stick-figure pose ONLY, zero face/identity transfer)
        is_pose_req = (
            image_gen.has_openpose()
            and bool(ref_image_path or (recent_ref_path and _PHOTO_FOLLOWUP_RE.search(user_text)))
            and bool(_POSE_REQ_RE.search(user_text))
        )

        # Photoshop-style edit on an attached (or just-shared) photo
        is_photo_edit = (
            not is_pose_req
            and image_gen.model_present()
            and bool(ref_image_path or (recent_ref_path and _PHOTO_FOLLOWUP_RE.search(user_text)))
            and bool(_PHOTO_EDIT_RE.search(user_text))
        )

        # Deterministic fast-path for explicit image commands, OpenPose, photo edits, & follow-up remakes
        explicit_img = (
            image_gen.model_present()
            and (
                is_pose_req
                or is_photo_edit
                or user_text.lower().startswith(("/imagine ", "/draw ", "/img "))
                or bool(_EXPLICIT_IMG_RE.match(user_text))
                or bool(image_gen.extract_image_prompt(user_text))
            )
        )
        if explicit_img:
            active_pose_path = (ref_image_path or recent_ref_path) if is_pose_req else None
            active_ref_path = None if is_pose_req else (ref_image_path or (recent_ref_path if is_photo_edit else None))
            active_ref_name = ref_image_name or (recent_ref_name if (is_photo_edit or is_pose_req) else None)
            edit_strength = 0.6

            # Enforce reference-photo safety check before any vision/rendering work
            if active_ref_path:
                ref_refusal = image_gen.check_ref_prompt(user_text)
                if ref_refusal:
                    yield ev(type="token", content=ref_refusal)
                    history.append({"role": "user", "content": user_text, "attachments": attached_pub})
                    history.append({"role": "assistant", "content": ref_refusal, "image": None, "image_prompt": None})
                    save_history(history)
                    yield ev(type="done", first_token_s=0, total_s=round(time.time() - t0, 2), model=active_model, route="auto:image", used_vision=False, tools_used=[])
                    return

            if user_text.lower().startswith(("/imagine ", "/draw ", "/img ")):
                prompt = user_text.split(" ", 1)[1].strip()
            elif active_ref_path:
                yield ev(type="activity", label=f"👁️ Analyzing '{active_ref_name}' to plan Photoshop edit…", pct=10)
                prompt, edit_strength = await resolve_photo_edit_prompt(user_text, active_ref_path, installed_models)
            else:
                architect = "my-ai:latest" if "my-ai:latest" in installed_models else active_model
                arch_caps = await get_model_caps(architect)
                yield ev(type="activity", label=f"🧠 {architect} crafting visual prompt…", pct=8)
                prompt = await resolve_image_prompt(user_text, history, False, architect, arch_caps)

            chosen_eng = "vulkan_sdxl" if active_pose_path else router.pick_image_engine(prompt, image_gen.available_engines())
            eng_label = "RealVisXL V5.0 + OpenPose (Vulkan GPU)" if active_pose_path else image_gen.active_model_label(chosen_eng)
            ref_note = f" using pose skeleton from '{active_ref_name}'" if active_pose_path else (f" editing '{active_ref_name}'" if active_ref_path else "")
            yield ev(type="status", content=f"[{eng_label}] Rendering{ref_note}: {prompt}...", say="Rendering now." if mode == "voice" else "")

            res = {"ok": False, "error": "Unknown error"}
            async for kind, *payload_args in run_image_job_streamed(
                prompt, active_model,
                ref_image_path=active_ref_path,
                strength=edit_strength,
                pose_image_path=active_pose_path,
            ):
                if kind == "progress":
                    yield ev(type="activity", label=payload_args[0], pct=payload_args[1])
                elif kind == "result":
                    res = payload_args[0]

            if res["ok"]:
                tag_extra = " · OpenPose skeleton" if res.get("used_pose") else (f" · photo edit ({edit_strength:.2f})" if res.get("used_ref") else "")
                meta = f"{res.get('engine', '')} · render {res['gen_s']}s{tag_extra}"
                yield ev(type="image", url=res["url"], prompt=prompt, meta=meta)
                generated_img_url, generated_img_prompt = res["url"], prompt
                reply = None
                if settings.get("image_review", True):
                    yield ev(type="activity", label="👁️ Vision model reviewing rendered image…", pct=96)
                    yield ev(type="tool", name="vision_review", label="Inspecting rendered image with vision model…")
                    reply = await review_rendered_image(res["url"], user_text, prompt, settings, installed_models)
                if not reply:
                    reply = f"Rendered: *{prompt}*" if mode == "text" else "Done. Here it is."
            else:
                reply = res["error"]
            yield ev(type="token", content=reply)
            history.append({"role": "user", "content": user_text, "attachments": attached_pub})
            history.append({"role": "assistant", "content": reply, "image": generated_img_url, "image_prompt": generated_img_prompt})
            save_history(history)
            route_out = "auto:openpose" if active_pose_path else ("auto:photo-edit" if active_ref_path else "auto:image")
            yield ev(type="done", first_token_s=0, total_s=round(time.time() - t0, 2), model=active_model, route=route_out, used_vision=bool(settings.get("image_review", True)), tools_used=["image"])
            return

        yield ev(type="activity", label=f"🧠 {active_model} ({route_tag}) thinking…", pct=None)

        turn_messages = list(messages)
        is_heavy = ":14b" in active_model.lower()
        timeout = httpx.Timeout(connect=10, read=360 if is_heavy else 240, write=30, pool=10)
        think_announced = False

        try:
            async with httpx.AsyncClient(timeout=timeout, trust_env=False) as c:
                for round_idx in range(MAX_TOOL_ROUNDS + 1):
                    round_tools = tools_schema if round_idx < MAX_TOOL_ROUNDS else None
                    num_pred = 300 if mode == "voice" else (2400 if enable_thinking else 1200)
                    payload = {
                        "model": active_model,
                        "messages": turn_messages,
                        "stream": True,
                        "keep_alive": "15m" if is_heavy else "60m",
                        "options": {
                            "num_ctx": 8192,
                            "num_predict": num_pred,
                            "temperature": temp,
                        },
                    }
                    if active_caps.get("thinking"):
                        payload["think"] = bool(enable_thinking)
                    if round_tools:
                        payload["tools"] = round_tools

                    round_content = ""
                    round_tool_calls = []

                    async with c.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as r:
                        if r.status_code != 200:
                            detail = (await r.aread()).decode(errors="ignore")[:300]
                            yield ev(type="error", content=f"Ollama error {r.status_code}: {detail}")
                            return
                        async for line in r.aiter_lines():
                            if not line:
                                continue
                            try:
                                chunk = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            msg = chunk.get("message") or {}
                            if msg.get("thinking") and not think_announced:
                                think_announced = True
                                yield ev(type="activity", label=f"💭 {active_model} reasoning step-by-step…", pct=None)
                            tok = msg.get("content") or ""
                            if tok:
                                if first is None:
                                    first = time.time() - t0
                                round_content += tok
                                full += tok
                                yield ev(type="token", content=tok)
                            if msg.get("tool_calls"):
                                round_tool_calls.extend(msg["tool_calls"])
                            if chunk.get("done"):
                                break

                    if not round_tool_calls:
                        break

                    # Execute tool calls and feed results back to the model
                    turn_messages.append({
                        "role": "assistant",
                        "content": round_content,
                        "tool_calls": round_tool_calls,
                    })

                    for tc in round_tool_calls:
                        fn = tc.get("function") or {}
                        fn_name = fn.get("name") or ""
                        args = fn.get("arguments") or {}
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                args = {}

                        if fn_name == "web_search":
                            q = str(args.get("query") or "").strip()
                            yield ev(type="activity", label=f'🔍 Searching web: "{q}"', pct=None)
                            yield ev(type="tool", name="web_search", label=f'Searching web: "{q}"')
                            tools_used.append("web")
                            result_text = await asyncio.to_thread(web_tools.tool_web_search, q)
                        elif fn_name == "fetch_webpage":
                            u = str(args.get("url") or "").strip()
                            yield ev(type="activity", label=f"🌐 Reading webpage…", pct=None)
                            yield ev(type="tool", name="fetch_webpage", label=f"Reading: {u}")
                            tools_used.append("web")
                            result_text = await asyncio.to_thread(web_tools.tool_fetch_webpage, u)
                        elif fn_name == "list_files":
                            p = str(args.get("path") or "orion").strip()
                            yield ev(type="activity", label=f"📂 Listing files: {p}", pct=None)
                            yield ev(type="tool", name="list_files", label=f"Listing: {p}")
                            tools_used.append("files")
                            result_text = await asyncio.to_thread(local_tools.tool_list_files, p)
                        elif fn_name == "read_file":
                            p = str(args.get("path") or "").strip()
                            sl = int(args.get("start_line") or 1)
                            el = int(args.get("end_line") or (sl + 199))
                            yield ev(type="activity", label=f"📖 Reading file: {p}", pct=None)
                            yield ev(type="tool", name="read_file", label=f"Reading: {p}")
                            tools_used.append("files")
                            result_text = await asyncio.to_thread(local_tools.tool_read_file, p, sl, el)
                        elif fn_name == "search_files":
                            q = str(args.get("query") or "").strip()
                            p = str(args.get("path") or "").strip()
                            lbl = f'"{q}"' + (f" in {p}" if p else "")
                            yield ev(type="activity", label=f"🔎 Searching files: {lbl}", pct=None)
                            yield ev(type="tool", name="search_files", label=f"Searching: {lbl}")
                            tools_used.append("files")
                            result_text = await asyncio.to_thread(local_tools.tool_search_files, q, p)
                        elif fn_name == "edit_file":
                            p = str(args.get("path") or "").strip()
                            tgt = str(args.get("target_text") or "")
                            rep = str(args.get("replacement_text") or "")
                            res_p, _ = local_tools._resolve_path(p)
                            apr_id = f"apr_{uuid.uuid4().hex[:10]}"
                            _pending_approvals[apr_id] = {"event": asyncio.Event(), "approved": False}
                            preview = f"--- REPLACE ---\n{tgt[:550]}\n+++ WITH +++\n{rep[:550]}"
                            yield ev(type="activity", label=f"⏸️ Waiting for permission to edit {p}…", pct=None)
                            yield ev(type="approval", id=apr_id, tool="edit_file", title="Edit File",
                                     target=str(res_p or p), preview=preview)
                            if await wait_for_approval(apr_id):
                                yield ev(type="activity", label=f"✏️ Editing file: {p}", pct=None)
                                yield ev(type="tool", name="edit_file", label=f"Edited: {p}")
                                tools_used.append("files")
                                result_text = await asyncio.to_thread(local_tools.tool_edit_file, p, tgt, rep)
                            else:
                                yield ev(type="tool", name="denied", label=f"Denied edit: {p}")
                                result_text = f"User denied permission to edit '{p}'."
                        elif fn_name == "write_file":
                            p = str(args.get("path") or "").strip()
                            cnt = str(args.get("content") or "")
                            res_p, _ = local_tools._resolve_path(p)
                            apr_id = f"apr_{uuid.uuid4().hex[:10]}"
                            _pending_approvals[apr_id] = {"event": asyncio.Event(), "approved": False}
                            preview = cnt[:1100] + (f"\n... ({len(cnt)} chars total)" if len(cnt) > 1100 else "")
                            yield ev(type="activity", label=f"⏸️ Waiting for permission to write {p}…", pct=None)
                            yield ev(type="approval", id=apr_id, tool="write_file", title="Write File",
                                     target=str(res_p or p), preview=preview)
                            if await wait_for_approval(apr_id):
                                yield ev(type="activity", label=f"💾 Writing file: {p}", pct=None)
                                yield ev(type="tool", name="write_file", label=f"Wrote: {p}")
                                tools_used.append("files")
                                result_text = await asyncio.to_thread(local_tools.tool_write_file, p, cnt)
                            else:
                                yield ev(type="tool", name="denied", label=f"Denied write: {p}")
                                result_text = f"User denied permission to write '{p}'."
                        elif fn_name == "run_command":
                            cmd_str = str(args.get("command") or "").strip()
                            cwd_str = str(args.get("cwd") or "").strip()
                            res_cwd, _ = local_tools._resolve_path(cwd_str) if cwd_str else (local_tools.BASE_DIR, None)
                            apr_id = f"apr_{uuid.uuid4().hex[:10]}"
                            _pending_approvals[apr_id] = {"event": asyncio.Event(), "approved": False}
                            yield ev(type="activity", label="⏸️ Waiting for permission to run command…", pct=None)
                            yield ev(type="approval", id=apr_id, tool="run_command", title="Run PowerShell Command",
                                     target=f"Working dir: {res_cwd or local_tools.BASE_DIR}", preview=cmd_str)
                            if await wait_for_approval(apr_id):
                                yield ev(type="activity", label="⚡ Executing PowerShell command…", pct=None)
                                yield ev(type="tool", name="run_command", label=f"Ran: {cmd_str[:60]}")
                                tools_used.append("exec")
                                result_text = await asyncio.to_thread(local_tools.tool_run_command, cmd_str, cwd_str)
                            else:
                                yield ev(type="tool", name="denied", label=f"Denied command: {cmd_str[:50]}")
                                result_text = f"User denied permission to run command: {cmd_str}"
                        elif fn_name == "generate_image":
                            prompt = str(args.get("prompt") or "").strip() or user_text
                            use_ref = bool(args.get("use_attached_photo")) and bool(ref_image_path)
                            use_path = ref_image_path if use_ref else None
                            ref_note = f" using '{attached_images[0]['filename']}'" if use_path else ""
                            yield ev(type="status", content=f"Rendering image{ref_note}: {prompt}...", say="Rendering now." if mode == "voice" else "")
                            tools_used.append("image")
                            res = {"ok": False, "error": "Unknown error"}
                            async for kind, *payload_args in run_image_job_streamed(prompt, active_model, ref_image_path=use_path):
                                if kind == "progress":
                                    yield ev(type="activity", label=payload_args[0], pct=payload_args[1])
                                elif kind == "result":
                                    res = payload_args[0]
                            if res["ok"]:
                                generated_img_url = res["url"]
                                generated_img_prompt = prompt
                                meta = f"{res.get('engine', '')} · render {res['gen_s']}s" + (" · photo edit" if res.get("used_ref") else "")
                                yield ev(type="image", url=generated_img_url, prompt=prompt, meta=meta)
                                result_text = f"Image successfully rendered and shown to the user for prompt: {prompt}"
                            else:
                                result_text = f"Image generation refused or failed: {res['error']}"
                        else:
                            result_text = f"Unknown tool: {fn_name}"

                        turn_messages.append({
                            "role": "tool",
                            "name": fn_name,
                            "content": result_text,
                        })
        except Exception as e:
            yield ev(type="error", content=f"Local model error: {e}")
            return

        # Fallback for <<IMG: ...>> tag OR hallucinated "Generating... Prompt: `...`" replies
        tag_match = re.search(r"<<IMG:\s*(.+?)\s*>>", full, flags=re.S)
        fallback_prompt = tag_match.group(1).strip() if tag_match else None
        if not fallback_prompt and not generated_img_url and image_gen.model_present() and _HALLUCINATED_RENDER_RE.search(full):
            fallback_prompt = _extract_hallucinated_prompt(full)
        if fallback_prompt and not generated_img_url:
            yield ev(type="status", content=f"Rendering image: {fallback_prompt}...", say="")
            tools_used.append("image")
            res = await run_image_job(fallback_prompt, active_model, ref_image_path=ref_image_path)
            if res["ok"]:
                generated_img_url = res["url"]
                generated_img_prompt = fallback_prompt
                meta_str = f"{res.get('engine', '')} · load {res['load_s']}s · render {res['gen_s']}s" + (" · img2img ref" if res.get("used_ref") else "")
                yield ev(type="image", url=generated_img_url, prompt=fallback_prompt, meta=meta_str)
            else:
                yield ev(type="error", content=res["error"])

        clean_full = re.sub(r"<<IMG:\s*.+?\s*>>", "", full, flags=re.S).strip()
        history.append({"role": "user", "content": user_text, "attachments": attached_pub})
        history.append({
            "role": "assistant",
            "content": clean_full or full,
            "image": generated_img_url,
            "image_prompt": generated_img_prompt,
        })
        save_history(history)
        yield ev(
            type="done",
            first_token_s=round(first or 0, 2),
            total_s=round(time.time() - t0, 2),
            model=active_model,
            route=route_tag,
            used_vision=need_vision,
            tools_used=sorted(set(tools_used)),
        )

    return StreamingResponse(stream(), media_type="text/event-stream")


def clean_for_speech(text: str) -> str:
    text = re.sub(r"<<IMG:\s*.+?\s*>>", "", text, flags=re.S)
    text = re.sub(r"```.*?```", " (code shown on screen) ", text, flags=re.S)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\*+|#+|_{2,}|>+", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


@app.get("/api/tts")
async def tts(text: str, gender: Optional[str] = None):
    settings = load_settings()
    g = gender if gender in VOICES else settings["gender"]
    spoken = clean_for_speech(text)[:1500]
    if not spoken:
        return Response(status_code=204)
    try:
        communicate = edge_tts.Communicate(spoken, VOICES[g]["voice"], rate="+5%")
        buf = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
        return Response(bytes(buf), media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(502, f"Voice service unavailable (needs internet): {e}")


@app.get("/api/history")
async def get_history():
    return {"messages": load_history()[-50:]}


@app.post("/api/clear")
async def clear_history():
    save_history([])
    return {"status": "cleared"}
