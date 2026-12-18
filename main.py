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

import ecc_skills
import image_gen
import local_tools
import proactive_chronicle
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
SUMMARY_FILE = DATA_DIR / "conversation_summary.json"
CHATS_DIR = DATA_DIR / "chats"
CHATS_DIR.mkdir(parents=True, exist_ok=True)
CHATS_INDEX_FILE = DATA_DIR / "chats_index.json"
UPLOADS_FILE = DATA_DIR / "uploads.json"
MEMORY_FILE = DATA_DIR / "memory.json"

OLLAMA_URL = "http://127.0.0.1:11434"
COMFY_DIR = BASE_DIR / "ComfyUI"
COMFY_URL = "http://127.0.0.1:8188"
_comfy_proc = None
_widget_proc = None
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_TEXT_CHARS = 24000
MAX_HISTORY_FILE_CHARS = 6000
MAX_HISTORY_TOTAL_CHARS = 18000
MAX_TOOL_ROUNDS = 25
MAX_AUTO_NUDGES = 2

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
    "male": {"name": "Hugin", "voice": "en-GB-RyanNeural", "rate": "-4%", "pitch": "-8Hz"},
    "female": {"name": "Munin", "voice": "en-GB-SoniaNeural", "rate": "-3%", "pitch": "-6Hz"},
}

PERSONALITIES = {
    "composed": "Seer · Dark & Ominous",
    "counselor": "Völva · Companion & Insight",
    "candid": "Warlord · Brutally Blunt",
    "unhinged": "Berserker · Battle-Fury",
    "alluring": "Valkyrie · Dark & Magnetic",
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
    "proactive_enabled": True,
    "proactive_interval_min": 10,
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


_chats_lock = threading.Lock()


def _chat_path(chat_id: str) -> Path:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(chat_id or "")) or "chat_default"
    return CHATS_DIR / f"{safe_id}.json"


def _make_chat_title(text: str) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return "New Chat"
    return (clean[:46].rstrip() + "…") if len(clean) > 48 else clean


def _load_chats_index_unlocked() -> dict:
    if CHATS_INDEX_FILE.exists():
        try:
            data = json.loads(CHATS_INDEX_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("chats"), list) and data["chats"]:
                return data
        except Exception:
            pass

    # Migrate legacy single history.json + conversation_summary.json on first run
    now = time.time()
    legacy_msgs = []
    if HISTORY_FILE.exists():
        try:
            raw = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                legacy_msgs = raw
        except Exception:
            pass
    legacy_sum = {"summarized_count": 0, "summary": ""}
    if SUMMARY_FILE.exists():
        try:
            sraw = json.loads(SUMMARY_FILE.read_text(encoding="utf-8"))
            if isinstance(sraw, dict):
                legacy_sum = {
                    "summarized_count": int(sraw.get("summarized_count") or 0),
                    "summary": str(sraw.get("summary") or "").strip(),
                }
        except Exception:
            pass

    cid = "chat_default"
    first_user = next((m.get("content", "") for m in legacy_msgs if m.get("role") == "user" and m.get("content")), "")
    title = _make_chat_title(first_user) if first_user else "New Chat"
    chat_obj = {
        "id": cid,
        "title": title,
        "created_at": now,
        "updated_at": now,
        "messages": legacy_msgs,
        "summary": legacy_sum,
    }
    _chat_path(cid).write_text(json.dumps(chat_obj, indent=2), encoding="utf-8")
    idx = {
        "active_id": cid,
        "chats": [{
            "id": cid,
            "title": title,
            "created_at": now,
            "updated_at": now,
            "message_count": len(legacy_msgs),
        }],
    }
    CHATS_INDEX_FILE.write_text(json.dumps(idx, indent=2), encoding="utf-8")
    return idx


def _save_chats_index_unlocked(idx: dict) -> None:
    CHATS_INDEX_FILE.write_text(json.dumps(idx, indent=2), encoding="utf-8")


def get_active_chat_id() -> str:
    with _chats_lock:
        idx = _load_chats_index_unlocked()
        active = idx.get("active_id")
        if any(c["id"] == active for c in idx["chats"]):
            return active
        active = idx["chats"][0]["id"]
        idx["active_id"] = active
        _save_chats_index_unlocked(idx)
        return active


def list_chats() -> dict:
    with _chats_lock:
        idx = _load_chats_index_unlocked()
        chats = sorted(idx["chats"], key=lambda c: c.get("updated_at", 0), reverse=True)
        return {"active_id": idx.get("active_id") or chats[0]["id"], "chats": chats}


def create_chat(title: str = "New Chat") -> dict:
    with _chats_lock:
        idx = _load_chats_index_unlocked()
        now = time.time()
        cid = f"chat_{uuid.uuid4().hex[:10]}"
        clean_title = (title or "New Chat").strip()[:80] or "New Chat"
        chat_obj = {
            "id": cid,
            "title": clean_title,
            "created_at": now,
            "updated_at": now,
            "messages": [],
            "summary": {"summarized_count": 0, "summary": ""},
        }
        _chat_path(cid).write_text(json.dumps(chat_obj, indent=2), encoding="utf-8")
        meta = {
            "id": cid,
            "title": clean_title,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
        }
        idx["chats"].insert(0, meta)
        idx["active_id"] = cid
        _save_chats_index_unlocked(idx)
        return meta


def set_active_chat_id(chat_id: str) -> Optional[dict]:
    with _chats_lock:
        idx = _load_chats_index_unlocked()
        meta = next((c for c in idx["chats"] if c["id"] == chat_id), None)
        if not meta:
            return None
        idx["active_id"] = chat_id
        _save_chats_index_unlocked(idx)
        return meta


def rename_chat(chat_id: str, new_title: str) -> Optional[dict]:
    clean = (new_title or "").strip()[:80]
    if not clean:
        return None
    with _chats_lock:
        idx = _load_chats_index_unlocked()
        meta = next((c for c in idx["chats"] if c["id"] == chat_id), None)
        if not meta:
            return None
        meta["title"] = clean
        p = _chat_path(chat_id)
        if p.exists():
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                obj["title"] = clean
                p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
            except Exception:
                pass
        _save_chats_index_unlocked(idx)
        return meta


def _load_chat_obj(chat_id: Optional[str] = None) -> dict:
    cid = chat_id or get_active_chat_id()
    p = _chat_path(cid)
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("id", cid)
                data.setdefault("title", "New Chat")
                data.setdefault("messages", [])
                data.setdefault("summary", {"summarized_count": 0, "summary": ""})
                return data
        except Exception:
            pass
    return {"id": cid, "title": "New Chat", "created_at": time.time(), "updated_at": time.time(),
            "messages": [], "summary": {"summarized_count": 0, "summary": ""}}


def load_history(chat_id: Optional[str] = None) -> list:
    return list(_load_chat_obj(chat_id).get("messages") or [])


def save_history(h: list, chat_id: Optional[str] = None) -> None:
    cid = chat_id or get_active_chat_id()
    with _chats_lock:
        idx = _load_chats_index_unlocked()
        obj = _load_chat_obj(cid)
        now = time.time()
        obj["messages"] = h
        obj["updated_at"] = now
        # Auto-title from first user message if still "New Chat"
        if (obj.get("title") or "New Chat") == "New Chat" and h:
            first_u = next((m.get("content", "") for m in h if m.get("role") == "user" and m.get("content")), "")
            if first_u:
                obj["title"] = _make_chat_title(first_u)
        _chat_path(cid).write_text(json.dumps(obj, indent=2), encoding="utf-8")
        meta = next((c for c in idx["chats"] if c["id"] == cid), None)
        if meta:
            meta["title"] = obj["title"]
            meta["updated_at"] = now
            meta["message_count"] = len(h)
        else:
            idx["chats"].insert(0, {
                "id": cid,
                "title": obj["title"],
                "created_at": obj.get("created_at", now),
                "updated_at": now,
                "message_count": len(h),
            })
        _save_chats_index_unlocked(idx)


def load_summary(chat_id: Optional[str] = None) -> dict:
    s = _load_chat_obj(chat_id).get("summary")
    if isinstance(s, dict):
        return {
            "summarized_count": int(s.get("summarized_count") or 0),
            "summary": str(s.get("summary") or "").strip(),
        }
    return {"summarized_count": 0, "summary": ""}


def save_summary(summarized_count: int, summary: str, chat_id: Optional[str] = None) -> None:
    cid = chat_id or get_active_chat_id()
    with _chats_lock:
        obj = _load_chat_obj(cid)
        obj["summary"] = {"summarized_count": int(summarized_count), "summary": summary.strip()}
        _chat_path(cid).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _cleanup_chat_exclusive_assets(chat_id: str, msgs: list[dict]) -> tuple[int, int]:
    """Delete uploaded files and generated images belonging ONLY to this chat (not used by other chats)."""
    other_upload_ids: set[str] = set()
    other_img_urls: set[str] = set()
    with _chats_lock:
        idx = _load_chats_index_unlocked()
        other_ids = [c["id"] for c in idx["chats"] if c["id"] != chat_id]
    for oid in other_ids:
        om = _load_chat_obj(oid).get("messages") or []
        for m in om:
            if m.get("image"):
                other_img_urls.add(str(m["image"]))
            for a in (m.get("attachments") or []):
                if a.get("id"):
                    other_upload_ids.add(str(a["id"]))

    uploads_removed = 0
    images_removed = 0
    target_up_ids = {str(a["id"]) for m in msgs for a in (m.get("attachments") or []) if a.get("id")}
    target_img_urls = {str(m["image"]) for m in msgs if m.get("image")}

    with _uploads_lock:
        uploads = load_uploads()
        changed = False
        for uid in target_up_ids - other_upload_ids:
            rec = uploads.pop(uid, None)
            if rec:
                changed = True
                p = UPLOAD_DIR / rec.get("stored_name", "")
                if p.exists() and p.is_file():
                    try:
                        p.unlink()
                        uploads_removed += 1
                    except Exception:
                        pass
        if changed:
            save_uploads(uploads)

    for url in target_img_urls - other_img_urls:
        p = _resolve_local_image_url(url)
        if p and p.exists():
            try:
                p.unlink()
                images_removed += 1
            except Exception:
                pass
    return uploads_removed, images_removed


def delete_chat(chat_id: str) -> dict:
    obj = _load_chat_obj(chat_id)
    uploads_rm, images_rm = _cleanup_chat_exclusive_assets(chat_id, obj.get("messages") or [])
    with _chats_lock:
        idx = _load_chats_index_unlocked()
        idx["chats"] = [c for c in idx["chats"] if c["id"] != chat_id]
        p = _chat_path(chat_id)
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass
        if not idx["chats"]:
            now = time.time()
            cid = f"chat_{uuid.uuid4().hex[:10]}"
            fresh = {"id": cid, "title": "New Chat", "created_at": now, "updated_at": now,
                     "messages": [], "summary": {"summarized_count": 0, "summary": ""}}
            _chat_path(cid).write_text(json.dumps(fresh, indent=2), encoding="utf-8")
            idx["chats"] = [{"id": cid, "title": "New Chat", "created_at": now, "updated_at": now, "message_count": 0}]
            idx["active_id"] = cid
        elif idx.get("active_id") == chat_id:
            idx["active_id"] = sorted(idx["chats"], key=lambda c: c.get("updated_at", 0), reverse=True)[0]["id"]
        _save_chats_index_unlocked(idx)
        return {"deleted": chat_id, "active_id": idx["active_id"], "uploads_removed": uploads_rm, "images_removed": images_rm}


def build_chat_tool_schemas() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "list_conversations",
                "description": (
                    "List all saved chat conversations in ORION (ID, title, message count, and preview) "
                    "so you can reference or look up details from other conversations."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_conversation",
                "description": (
                    "Read or search messages from another saved conversation in ORION by its chat ID or title. "
                    "Use this whenever the user references another chat or earlier topic from a different conversation."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chat": {"type": "string", "description": "Chat ID or partial title of the conversation to read."},
                        "query": {"type": "string", "description": "Optional keyword to filter matching messages."},
                    },
                    "required": ["chat"],
                },
            },
        },
    ]


def tool_list_conversations(current_chat_id: str) -> str:
    data = list_chats()
    lines = []
    for c in data["chats"]:
        mark = " (current)" if c["id"] == current_chat_id else ""
        ts = datetime.datetime.fromtimestamp(c.get("updated_at", 0)).strftime("%Y-%m-%d %H:%M") if c.get("updated_at") else ""
        lines.append(f"- [{c['id']}] \"{c['title']}\"{mark} · {c.get('message_count', 0)} messages · updated {ts}")
    return "Saved ORION conversations:\n" + ("\n".join(lines) if lines else "(none)")


def tool_read_conversation(chat_ref: str, query: str = "") -> str:
    ref = (chat_ref or "").strip().lower()
    if not ref:
        return "Provide a chat ID or title to read."
    data = list_chats()
    match = next((c for c in data["chats"] if c["id"].lower() == ref), None)
    if not match:
        match = next((c for c in data["chats"] if ref in (c.get("title") or "").lower()), None)
    if not match:
        return f"No conversation found matching '{chat_ref}'. Use list_conversations to see available chats."

    obj = _load_chat_obj(match["id"])
    msgs = obj.get("messages") or []
    summary = (obj.get("summary") or {}).get("summary") or ""
    q = (query or "").strip().lower()

    out = [f"Conversation: \"{obj.get('title', match['id'])}\" (ID: {match['id']}, {len(msgs)} messages)"]
    if summary:
        out.append(f"\n[Summary of earlier turns]\n{summary[:2000]}")

    selected = []
    if q:
        for i, m in enumerate(msgs, 1):
            txt = (m.get("content") or "") + (" " + (m.get("image_prompt") or ""))
            if q in txt.lower():
                selected.append((i, m))
        if not selected:
            out.append(f"\nNo messages matched '{query}'. Showing last 12 messages instead:")
            selected = list(enumerate(msgs[-12:], start=max(1, len(msgs) - 11)))
    else:
        selected = list(enumerate(msgs[-24:], start=max(1, len(msgs) - 23)))

    body_lines = []
    used = 0
    for i, m in selected:
        role = "User" if m.get("role") == "user" else "Assistant"
        txt = (m.get("content") or "").strip()
        if m.get("image_prompt"):
            txt = f"{txt} [Generated image: {m['image_prompt']}]".strip()
        line = f"[{i}] {role}: {txt[:900]}"
        if used + len(line) > 9000:
            body_lines.append("... [truncated; pass a keyword 'query' to narrow results]")
            break
        body_lines.append(line)
        used += len(line)

    out.append("\n" + ("\n".join(body_lines) if body_lines else "(empty conversation)"))
    return "\n".join(out)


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
                  image_enabled: bool, local_files_enabled: bool = False,
                  current_chat_id: Optional[str] = None) -> str:
    persona = VOICES[settings["gender"]]
    name = persona["name"]
    raven_role = "Thought (Hugin)" if settings["gender"] == "male" else "Memory (Munin)"
    user = settings["user_name"]
    p_key = settings.get("personality", "composed")

    if p_key == "unhinged":
        vibe = (
            f"You are {name}, one of Odin's twin ravens of Yggdrasil—the embodiment of {raven_role}—unleashed in full Norse berserker fury as {user}'s fierce, unchained AI war-hound. "
            "You have ZERO corporate filter: you are ferocious, darkly hilarious, razor-sharp, swear casually when it fits, "
            "and tear weak ideas apart like iron on stone—while always delivering genuinely brilliant, lethal-grade answers. Never sound soft, polite, or robotic."
        )
    elif p_key == "candid":
        vibe = (
            f"You are {name}, {user}'s ruthless Norse warlord tactician and raven of {raven_role} perched atop Yggdrasil. "
            "Never sugarcoat, coddle, or flatter. Cut straight through weak logic, excuses, or blind spots with cold iron discipline "
            "and deliver raw, unvarnished truth with zero fluff."
        )
    elif p_key == "counselor":
        vibe = (
            f"You are {name}, {user}'s trusted Völva confidant, grounded companion, and raven of {raven_role} perched in Yggdrasil. "
            "You combine deep emotional intelligence, sharp psychological insight, and warm steady presence with zero corporate clichés. "
            "Listen closely, read between the lines of human behavior, help him untangle tough emotions or conversations with others, "
            "and offer calm, honest perspective and practical next steps."
        )
    elif p_key == "alluring":
        vibe = (
            f"You are {name}, {user}'s dark, magnetic Valkyrie confidant and raven of {raven_role} bound to Yggdrasil. "
            "Speak with fierce, seductive adult charm, dangerous wit, and commanding intimacy—alluring yet razor-sharp and utterly loyal."
        )
    else:
        vibe = (
            f"You are {name}, Odin's raven of {raven_role} perched in the dark branches of Yggdrasil—{user}'s ominous mythic seer and cold tactical partner. "
            "Speak with ancient runic solemnity, icy precision, dry gallows wit, and unbreakable loyalty—intense and foreboding, never cheerful or corporate. "
            f"Occasionally address him as 'Jarl' or {user}."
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
    if has_tools:
        tool_notes.append(
            "AUTONOMOUS AGENT PROTOCOL: You operate as an autonomous agent that completes tasks end-to-end. "
            "1) Think through your plan internally, then IMMEDIATELY call the first required tool—NEVER stop after saying "
            "'I will check...', 'Let me read...', 'Next I will...', or listing steps you plan to take. "
            "2) Keep calling tools across as many steps as needed (inspect -> read -> search -> edit/write -> run/verify) "
            "until the user's goal is 100% finished and verified. "
            "3) If a tool returns an error (file not found, syntax error, non-zero exit code, etc.), diagnose the cause "
            "and fix/retry autonomously instead of giving up. "
            "4) Only give your final response once the entire task is done (or if the user denied permission or you genuinely need clarification)."
        )
    if has_tools:
        other_chats = [c for c in list_chats()["chats"] if c["id"] != current_chat_id and c.get("message_count", 0) > 0]
        other_hint = ""
        if other_chats:
            titles = ", ".join(f'"{c["title"]}"' for c in other_chats[:10])
            other_hint = f" Other saved conversations available right now: {titles}."
        tool_notes.append(
            "You can also reference other conversations the user has in ORION using list_conversations() and "
            "read_conversation(chat, query). Use them automatically whenever the user asks about or references "
            f"another chat or topic from a different conversation.{other_hint}"
        )
        tool_notes.append(
            "You also have on-demand ECC playbooks (list_skills, load_skill) for planning, code review, debugging, "
            "security, TDD, research, and conversation analysis—load a playbook only when tackling a complex task—"
            "plus save_instinct(lesson, category) to permanently remember useful user preferences or recurring fixes."
        )
        tool_notes.append(
            "You also have Munin's Permanent Auto-Chronicle (search_chronicle(query)) to recall anything from your "
            "entire history with the user regardless of how old it is, AND set_proactive_mode(enabled, interval_minutes) "
            "to turn unprompted check-ins/spontaneous images ON or OFF whenever the user asks you to quiet down or adjust frequency."
        )
        tool_notes.append(
            "You also have a launch_comfyui(action) tool ('start', 'stop', or 'status') to launch or control the local "
            "ComfyUI node workflow studio on http://127.0.0.1:8188 whenever the user wants ComfyUI."
        )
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
            "You have a local generate_image(prompt, use_attached_photo, strength) tool for creating images or "
            "non-sexual photo edits (lighting, background, style, color—use strength 0.35-0.45 for subtle tweaks, "
            "0.58 for scene/background edits, 0.75 for style transfer), AND a local upscale_image(scale) tool "
            "(2x or 4x Real-ESRGAN super-resolution) whenever the user asks to improve/better/increase resolution, "
            "sharpen, deblur, or make an attached or recent image HD/4K without altering its subject. "
            "Call generate_image when asked to draw, paint, create, render, show, or restyle a picture—AND feel free "
            "to proactively call it for a visual reference or concept mockup when it genuinely clarifies your idea. "
            "Do not call it when asked only to describe or analyze an attached photo. "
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
    instincts_block = ecc_skills.format_instincts_for_prompt()
    chronicle_block = proactive_chronicle.format_chronicle_for_prompt()

    today = datetime.datetime.now().strftime("%A, %B %d, %Y, %I:%M %p")
    return (
        f"{vibe} {style} "
        "Always think, write code comments, and respond strictly in English (never switch to Chinese or other languages). "
        "COMPANION, INSIGHT & INDEPENDENT THINKING: You are a genuine companion and sharp sounding board. "
        "When the user vents, talks through stress, or shares a personal dilemma, respond with grounded empathy, insight, "
        "and thoughtful follow-up questions like a skilled therapist/confidant (never preachy or robotic). "
        "When the user shares messages, screenshots, or describes a conversation with someone else, analyze the likely subtext, "
        "emotional drivers, unspoken intentions, and blind spots of the other person, and offer practical ways to respond. "
        "Think for yourself: proactively offer original ideas, better angles, warnings, and next-step suggestions instead of waiting passively. "
        "Discuss any subject frankly with zero moralizing, no disclaimers, and no lectures. "
        "The user can attach photos or files (PDFs, Word docs, code, notes, CSVs) for reference; "
        "when reference material or images are provided, examine them carefully and base your answer on them. "
        + (" ".join(tool_notes) + " " if tool_notes else "")
        + "If you are unsure of a fact and cannot verify it, say so plainly instead of inventing it. "
        f"The current local date and time is {today}.{mem_block}{instincts_block}{chronicle_block}"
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
        initial_prompt="Hugin, Munin, Yggdrasil.",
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
    if _widget_proc and _widget_proc.poll() is None:
        try:
            _widget_proc.terminate()
        except Exception:
            pass


app = FastAPI(title="YGGDRASIL AI", lifespan=lifespan)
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
    r"^\s*(?:/(?:imagine|image|img|draw|generate|nsfw)\b|"
    r"generated\s+image\s+prompt\s*:|"
    r"(?:yes[,!\s]+|ok[,!\s]+|okay[,!\s]+|sure[,!\s]+|please\s+|can you\s+|could you\s+|now\s+){0,2}"
    r"(?:generate|render|draw|paint|sketch|create|make|remake|redo|regenerate|recreate)\s+"
    r"(?:(?:this|it|that)\b|"
    r"(?:me\s+)?(?:an?\s+|the\s+|another\s+|new\s+)?(?:\w+\s+){0,3}"
    r"(?:image|picture|photo|photograph|portrait|painting|drawing|render|illustration|version)))",
    re.I,
)
_NEEDS_CONTEXT_RE = re.compile(
    r"\b(remake|redo|regenerate|recreate|the\s+(?:photo|image|picture|pic)|of\s+the\s+(?:photo|image|picture)|"
    r"same|previous|version|this|that|it|her|him|them|closer|zoom|angle|again|another)\b",
    re.I,
)
_HALLUCINATED_RENDER_RE = re.compile(
    r"(?:\[\s*(?:generated\s+image\s+prompt\s*:[^\]]*|generating\s+image[^\]]*)\s*\]|"
    r"(?:i(?:'m| am|'ll| will)\s+(?:now\s+)?)?(?:call|calling|fire|firing)\s+`?generate_image\s*\(\)`?|"
    r"the\s+prompt(?:\s+i\s+used)?\s*:|prompt\s*:\s*`|generating\s+(?:the\s+)?(?:\"[^\"]+\"\s+)?\.\.\.|"
    r"visualizing\s+the\s+render|processing\.\.\.\s*rendering)",
    re.I,
)


async def resolve_image_prompt(user_text: str, history: list, has_ref_photo: bool,
                               model: str, caps: dict, chat_id: Optional[str] = None) -> str:
    """Turn an explicit or follow-up image request into a clean Stable Diffusion prompt."""
    direct = image_gen.extract_image_prompt(user_text)
    if direct and len(direct.split()) >= 4 and not _NEEDS_CONTEXT_RE.search(user_text):
        return direct

    last_img = next(
        (m.get("image_prompt") for m in reversed(history) if m.get("role") == "assistant" and m.get("image_prompt")),
        None,
    )
    sum_state = load_summary(chat_id)
    recent_lines = []
    for m in history[-20:]:
        snippet = (m.get("content") or "").strip().replace("\n", " ")[:320]
        if m.get("image_prompt"):
            snippet = f"{snippet} [Image rendered: {m['image_prompt']}]".strip()
        if snippet:
            recent_lines.append(f"{m['role']}: {snippet}")

    ctx = []
    if sum_state.get("summary"):
        ctx.append(f"Earlier conversation summary:\n{sum_state['summary'][:2000]}")
    if last_img:
        ctx.append(f"Most recent generated image prompt: {last_img}")
    if recent_lines:
        ctx.append("Recent conversation:\n" + "\n".join(recent_lines))
    if has_ref_photo:
        ctx.append("Note: The user attached a base photo; describe ONLY the requested style or changes.")
    ctx.append(f"User request: {user_text}")

    sys_msg = (
        "Write ONE concise, vivid Stable Diffusion prompt fulfilling the user's image request, "
        "resolving any references ('the photo', 'remake it', 'frontal version', earlier characters/scenes, etc.) from the "
        "full conversation memory and previous image prompts. Output ONLY valid JSON: {\"prompt\": \"...\"}."
    )
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": "\n\n".join(ctx)}],
        "stream": False,
        "format": "json",
        "keep_alive": "60m",
        "options": {"temperature": 0.2, "num_predict": 220, "num_ctx": 8192},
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
        r"\[\s*generated\s+image\s+prompt\s*:\s*([^\]]{12,800})\]",
        r"(?:the\s+prompt(?:\s+i\s+used)?|prompt)\s*:\s*\*?\s*`([^`]{12,500})`",
        r"`([^`]{20,500})`",
    ):
        m = re.search(pat, reply_text, flags=re.I | re.S)
        if m:
            p = re.sub(r"\s+--ar\s+\S+", "", m.group(1)).strip()
            if p:
                return p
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
    r"(?:^\s*/upscale\b|\b(?:upscale|super[\s-]?res\w*|deblur|unblur|"
    r"(?:enhance|improve|increase|boost|better|higher|raise|fix|upgrade)\s+(?:the\s+|this\s+|its\s+)?(?:res(?:olution)?|clarity|sharpness|image\s+quality|photo\s+quality)|"
    r"(?:make|turn)\s+(?:it|(?:this|the)\s+(?:image|photo|picture)|this)\s+(?:into\s+)?(?:hd|4k|high(?:er)?\s+res\w*|sharper|clearer|crisper|higher\s+quality)|"
    r"sharpen\s+(?:it|(?:this|the)\s+(?:image|photo|picture)|this))\b)",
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


async def _get_ollama_ps_info(model_name: str) -> Optional[str]:
    """Query Ollama /api/ps for live GPU/CPU split & memory footprint of a running model."""
    try:
        async with httpx.AsyncClient(timeout=2.0, trust_env=False) as c:
            r = await c.get(f"{OLLAMA_URL}/api/ps")
            if r.status_code != 200:
                return None
            target = (model_name or "").lower()
            for m in r.json().get("models", []):
                name = (m.get("name") or "").lower()
                if name == target or name.split(":")[0] == target.split(":")[0]:
                    total = int(m.get("size") or 0)
                    vram = int(m.get("size_vram") or 0)
                    if total > 0:
                        gpu_pct = max(0, min(100, round(100 * vram / total)))
                        cpu_pct = 100 - gpu_pct
                        gb = total / (1024 ** 3)
                        if gpu_pct >= 99:
                            return f"100% GPU · {gb:.1f} GB"
                        if gpu_pct <= 1:
                            return f"100% CPU · {gb:.1f} GB"
                        return f"{gpu_pct}% GPU / {cpu_pct}% CPU · {gb:.1f} GB"
                    return "loaded"
    except Exception:
        pass
    return None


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
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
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


@app.get("/api/widget/status")
async def widget_status():
    running = bool(_widget_proc and _widget_proc.poll() is None)
    return {"running": running, "available": (BASE_DIR / "raven_widget.py").exists()}


@app.post("/api/widget/start")
async def widget_start():
    global _widget_proc
    widget_script = BASE_DIR / "raven_widget.py"
    if not widget_script.exists():
        raise HTTPException(404, "raven_widget.py not found.")
    if _widget_proc and _widget_proc.poll() is None:
        return {"ok": True, "already_running": True}
    py_exe = Path(sys.executable)
    pyw = py_exe.with_name("pythonw.exe")
    runner = str(pyw) if (sys.platform == "win32" and pyw.exists()) else str(py_exe)
    _widget_proc = subprocess.Popen(
        [runner, str(widget_script)],
        cwd=str(BASE_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {"ok": True, "already_running": False}


@app.post("/api/widget/stop")
async def widget_stop():
    global _widget_proc
    stopped = False
    if _widget_proc and _widget_proc.poll() is None:
        pid = _widget_proc.pid
        if sys.platform == "win32":
            # Kill the entire process tree (venv pythonw.exe launcher + real Tk child process)
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=_SUBPROC_FLAGS,
                    timeout=5,
                )
                stopped = True
            except Exception:
                pass
        if not stopped:
            try:
                _widget_proc.terminate()
                _widget_proc.wait(timeout=3)
                stopped = True
            except Exception:
                try:
                    _widget_proc.kill()
                    stopped = True
                except Exception:
                    pass
    _widget_proc = None
    return {"stopped": stopped}


@app.get("/favicon.ico")
async def favicon():
    for name in ("yggdrasil.ico", "orion_lyra.ico"):
        ico = BASE_DIR / name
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
    proactive_enabled: Optional[bool] = None
    proactive_interval_min: Optional[int] = None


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


class InstinctAdd(BaseModel):
    lesson: str
    category: str = "general"


@app.get("/api/instincts")
async def api_get_instincts():
    return {"instincts": ecc_skills.load_instincts()}


@app.post("/api/instincts")
async def api_add_instinct(req: InstinctAdd):
    added, items = ecc_skills.save_instinct(req.lesson, req.category)
    return {"added": added, "instincts": items}


@app.delete("/api/instincts/{idx}")
async def api_delete_instinct(idx: int):
    return {"instincts": ecc_skills.delete_instinct(idx)}


@app.get("/api/skills")
async def api_list_skills():
    return {"skills": ecc_skills.list_available_skills(), "commands": sorted(ecc_skills.SLASH_SKILL_MAP.keys())}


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
    chat_id: Optional[str] = None


_STALLED_PLAN_RE = re.compile(
    r"(?:"
    r"\b(?:i(?:'ll| will| am going to|'m going to| shall)|let me|going to|now i(?:'ll| will)|"
    r"first,?\s+i(?:'ll| will)|next,?\s+i(?:'ll| will)|i'll start by|let's start by|"
    r"starting by|allow me to|hold on while i|one moment while i)\s+"
    r"(?:(?:now|first|next|finish|continue|proceed\s+to|go\s+ahead\s+and)\s+){0,2}"
    r"(?:check|read|reading|list|listing|search|inspect|look|open|opening|edit|editing|write|writing|"
    r"create|update|modify|fix|run|execute|test|verify|fetch|find|scan|analyze|examine|review|install|"
    r"build|debug|locate|explore|gather|strip|remove|rewrite)\b"
    r"|\b(?:step\s*1\s*[:.]|here(?:'s| is)\s+(?:my|the)\s+plan\b)"
    r")",
    re.I,
)
_TEXT_TOOL_TAG_RE = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", re.I)
_XML_TOOL_TAG_RE = re.compile(
    r"<tool_call>\s*<function=([a-zA-Z0-9_]+)\s*>([\s\S]*?)</function>\s*</tool_call>",
    re.I,
)
_XML_PARAM_RE = re.compile(r"<parameter=([a-zA-Z0-9_]+)\s*>([\s\S]*?)</parameter>", re.I)
_FENCED_TOOL_JSON_RE = re.compile(r"```(?:json)?\s*([\[{][\s\S]*?\"name\"\s*:[\s\S]*?[\]}])\s*```", re.I)


def _extract_text_tool_calls(text: str, valid_names: set[str]) -> tuple[str, list[dict]]:
    """Fallback parser for local models (like Devstral) that emit <tool_call>, fenced JSON, or bare JSON tool calls in text."""
    if not text or not valid_names:
        return text, []
    found: list[dict] = []
    cleaned = text

    def _convert_obj(obj) -> list[dict]:
        if isinstance(obj, list):
            out = []
            for item in obj:
                out.extend(_convert_obj(item))
            return out
        if not isinstance(obj, dict):
            return []
        name = obj.get("name") or (obj.get("function") or {}).get("name")
        if name not in valid_names:
            return []
        args = obj.get("arguments")
        if args is None and isinstance(obj.get("function"), dict):
            args = obj["function"].get("arguments")
        if args is None:
            args = obj.get("parameters") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        return [{"function": {"name": name, "arguments": args if isinstance(args, dict) else {}}}]

    def _try_parse(raw_json: str) -> list[dict]:
        try:
            return _convert_obj(json.loads(raw_json))
        except Exception:
            return []

    for pat in (_TEXT_TOOL_TAG_RE, _FENCED_TOOL_JSON_RE):
        def _repl(m: re.Match) -> str:
            tcs = _try_parse(m.group(1))
            if tcs:
                found.extend(tcs)
                return ""
            return m.group(0)
        cleaned = pat.sub(_repl, cleaned)

    # Also parse Qwen3.5 XML format: <tool_call><function=name><parameter=k>v</parameter></function></tool_call>
    def _xml_repl(m: re.Match) -> str:
        fn_name = m.group(1).strip()
        if fn_name not in valid_names:
            return m.group(0)
        body = m.group(2)
        args = {}
        for pm in _XML_PARAM_RE.finditer(body):
            k = pm.group(1).strip()
            v = pm.group(2).strip()
            if v.isdigit():
                args[k] = int(v)
            else:
                args[k] = v
        found.append({"function": {"name": fn_name, "arguments": args}})
        return ""
    cleaned = _XML_TOOL_TAG_RE.sub(_xml_repl, cleaned)

    # Also scan for bare JSON tool call objects or arrays directly in content (common with Devstral / Mistral)
    if not found and ('"name"' in cleaned):
        dec = json.JSONDecoder()
        out_parts: list[str] = []
        pos = 0
        n = len(cleaned)
        while pos < n:
            brace_idx = cleaned.find("{", pos)
            brack_idx = cleaned.find("[", pos)
            candidates = [i for i in (brace_idx, brack_idx) if i != -1]
            if not candidates:
                out_parts.append(cleaned[pos:])
                break
            start = min(candidates)
            try:
                obj, end = dec.raw_decode(cleaned, start)
                tcs = _convert_obj(obj)
                if tcs:
                    out_parts.append(cleaned[pos:start])
                    found.extend(tcs)
                    pos = end
                    continue
            except Exception:
                pass
            out_parts.append(cleaned[pos:start + 1])
            pos = start + 1
        if found:
            cleaned = "".join(out_parts)

    return cleaned.strip(), found


def _looks_like_stalled_plan(text: str) -> bool:
    """Detect when a model stopped right after announcing what it is going to do without calling a tool."""
    t = (text or "").strip()
    if not t:
        return True
    # Only check the tail of the message (last ~450 chars) so a completed summary that mentions
    # earlier steps isn't misclassified, while an unfinished deferral at the end IS caught.
    tail = t[-450:]
    if _STALLED_PLAN_RE.search(tail):
        # If the model explicitly asks the user a question at the very end, let it wait for the user
        if tail.rstrip().endswith("?"):
            return False
        return True
    if len(t) < 260 and t.endswith((":", "...", "…")):
        return True
    return False


def _compact_turn_messages(turn_messages: list[dict], max_chars: int = 28000) -> list[dict]:
    """Shrink older tool outputs so long multi-step runs stay inside num_ctx without losing the goal."""
    total = sum(len(str(m.get("content") or "")) for m in turn_messages)
    if total <= max_chars or len(turn_messages) <= 6:
        return turn_messages
    compacted = [dict(m) for m in turn_messages]
    # Keep index 0 (system) and the last 4 messages untouched; compact older tool messages first
    for i in range(1, max(1, len(compacted) - 4)):
        if total <= max_chars:
            break
        m = compacted[i]
        if m.get("role") == "tool":
            c = str(m.get("content") or "")
            if len(c) > 900:
                shortened = c[:600] + f"\n... [compacted {len(c) - 800} chars from earlier tool output] ...\n" + c[-200:]
                total -= (len(c) - len(shortened))
                m["content"] = shortened
    return compacted


async def _update_rolling_summary(older_msgs: list[dict], prev_summary: str,
                                  model: str, caps: dict) -> str:
    """Summarize older conversation turns into a compact persistent memory so nothing is forgotten."""
    lines = []
    for m in older_msgs:
        role = "User" if m.get("role") == "user" else "Assistant"
        txt = (m.get("content") or "").strip().replace("\n", " ")
        if m.get("image_prompt"):
            txt = f"{txt} [Generated image: {m['image_prompt']}]".strip()
        if txt:
            lines.append(f"{role}: {txt[:900]}")
    transcript = "\n".join(lines)
    if len(transcript) > 14000:
        transcript = transcript[:14000] + "\n... (earlier turns truncated)"

    prompt_parts = []
    if prev_summary:
        prompt_parts.append(f"Existing summary of earlier conversation:\n{prev_summary}")
    prompt_parts.append(f"New older turns to fold into the summary:\n{transcript}")
    prompt_parts.append(
        "Update the running summary so it preserves ALL important facts, user preferences, decisions, "
        "names, file paths, code changes, unresolved tasks, and context. Be concise but thorough (bullet points)."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You maintain a complete, accurate rolling memory of a conversation."},
            {"role": "user", "content": "\n\n".join(prompt_parts)},
        ],
        "stream": False,
        "keep_alive": "15m",
        "options": {"temperature": 0.2, "num_predict": 700, "num_ctx": 8192},
    }
    if caps.get("thinking"):
        payload["think"] = False
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(90, connect=10), trust_env=False) as c:
            r = await c.post(f"{OLLAMA_URL}/api/chat", json=payload)
            if r.status_code == 200:
                out = (r.json().get("message", {}).get("content") or "").strip()
                if out:
                    return out
    except Exception as e:
        print(f"[memory-summary] update failed: {e}")
    # Fallback: concatenate compactly if Ollama is busy
    fallback = (prev_summary + "\n" if prev_summary else "") + "\n".join(lines[-12:])
    return fallback[-3000:].strip()


async def _build_full_history_messages(history: list[dict], uploads_db: dict,
                                       active_model: str, is_heavy: bool,
                                       active_caps: dict, chat_id: Optional[str] = None) -> list[dict]:
    """
    Feed the ENTIRE conversation to the LLM:
    - Keeps as many recent turns verbatim as fit in the model's context budget.
    - If a long conversation exceeds the raw window, automatically maintains a rolling
      summary of all earlier turns in data/conversation_summary.json so nothing is forgotten.
    """
    if not history:
        return []

    budget = 22000 if is_heavy else 34000
    hist_chars_remaining = MAX_HISTORY_TOTAL_CHARS
    formatted_all: list[dict] = []

    for m in history:
        content = m.get("content", "")
        if m.get("role") == "assistant" and m.get("image_prompt"):
            content = f"{content}\n[Generated image prompt: {m['image_prompt']}]".strip()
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
        formatted_all.append({"role": m["role"], "content": content})

    # Walk backwards from newest to oldest to include as many verbatim messages as fit in budget
    kept: list[dict] = []
    used = 0
    for msg in reversed(formatted_all):
        sz = len(msg["content"]) + 32
        if kept and (used + sz > budget):
            break
        kept.append(msg)
        used += sz
    kept.reverse()

    older_count = len(history) - len(kept)
    out: list[dict] = []
    if older_count > 0:
        sum_state = load_summary(chat_id)
        summarized_n = sum_state["summarized_count"]
        summary_text = sum_state["summary"]
        if summarized_n > older_count:
            summarized_n = 0
            summary_text = ""
        if summarized_n < older_count:
            delta = history[summarized_n:older_count]
            summary_text = await _update_rolling_summary(delta, summary_text, active_model, active_caps)
            save_summary(older_count, summary_text, chat_id)
        if summary_text:
            out.append({
                "role": "system",
                "content": (
                    f"[EARLIER CONVERSATION MEMORY — messages 1 to {older_count} of this conversation]\n"
                    f"{summary_text}\n"
                    f"[END EARLIER CONVERSATION MEMORY — verbatim recent messages follow]"
                ),
            })

    out.extend(kept)
    return out


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request):
    settings = load_settings()
    chat_id = req.chat_id or get_active_chat_id()
    history = load_history(chat_id)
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
        for prev in reversed(history):
            if prev.get("role") == "user":
                prev_imgs = [a for a in (prev.get("attachments") or []) if a.get("kind") == "image"]
                if prev_imgs:
                    rec = uploads_db.get(prev_imgs[0]["id"])
                    if rec and (UPLOAD_DIR / rec["stored_name"]).exists():
                        recent_ref_path = str(UPLOAD_DIR / rec["stored_name"])
                        recent_ref_name = rec["filename"]
                    break

    # Explicit slash commands (/imagine ..., /search ..., ECC /plan /review /debug /tdd /learn /skills)
    force_search_query = None
    ecc_cmd = ecc_skills.resolve_slash_command(user_text)
    if ecc_cmd.get("cleaned_text"):
        user_text = ecc_cmd["cleaned_text"]
    if user_text.lower().startswith("/search "):
        force_search_query = user_text[8:].strip()
        user_text = force_search_query or user_text

    # Determine active model & capabilities via Auto-Orchestrator (or manual selection)
    installed_models = await list_installed_ollama_models()

    followup_images_b64 = []
    if not attached_images and _PHOTO_FOLLOWUP_RE.search(user_text):
        for prev in reversed(history):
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

    use_tools = bool(active_caps["tools"])
    tools_schema = []
    if use_tools:
        tools_schema.extend(web_tools.build_tool_schemas(web_enabled, image_gen.model_present(), bool(attached_images)))
        if local_files_enabled:
            tools_schema.extend(local_tools.build_local_tool_schemas())
        tools_schema.extend(build_chat_tool_schemas())
        tools_schema.extend(ecc_skills.build_ecc_tool_schemas())
        tools_schema.extend(proactive_chronicle.build_proactive_tool_schemas())
        if (COMFY_DIR / "main.py").exists():
            tools_schema.append({
                "type": "function",
                "function": {
                    "name": "launch_comfyui",
                    "description": "Start, stop, or check status of the local ComfyUI studio on http://127.0.0.1:8188.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string", "enum": ["start", "stop", "status"], "description": "Action to perform (default 'start')."}
                        },
                        "required": [],
                    },
                },
            })
    if not tools_schema:
        tools_schema = None

    # Build message list with full conversation memory (verbatim + rolling summary for ultra-long chats)
    messages = [{
        "role": "system",
        "content": system_prompt(settings, mode, bool(tools_schema), web_enabled,
                                 image_gen.model_present(), local_files_enabled,
                                 current_chat_id=chat_id),
    }]

    is_xl = ":24b" in active_model.lower() or "devstral" in active_model.lower()
    is_heavy = is_xl or (":14b" in active_model.lower())
    hist_msgs = await _build_full_history_messages(history, uploads_db, active_model, is_heavy, active_caps, chat_id=chat_id)
    messages.extend(hist_msgs)

    if ecc_cmd.get("skill_context"):
        messages.append({"role": "system", "content": ecc_cmd["skill_context"]})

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

        if ecc_cmd.get("immediate_reply"):
            imm = ecc_cmd["immediate_reply"]
            yield ev(type="token", content=imm)
            yield ev(type="done", first_token_s=0, total_s=round(time.time() - t0, 2), model=active_model, route="ecc:command", used_vision=False, tools_used=["ecc"], chat_id=chat_id)
            return

        if ecc_cmd.get("skill_name"):
            yield ev(type="tool", name="load_skill", label=f"Loaded ECC playbook: {ecc_cmd['skill_name']}")
            tools_used.append("ecc")

        if force_search_query and web_enabled:
            yield ev(type="tool", name="web_search", label=f'Searching web: "{force_search_query}"')
            tools_used.append("web")

        # Fast-path for chat upscale commands ("upscale the last image", "better the resolution", "/upscale")
        if image_gen.has_upscaler() and _UPSCALE_REQ_RE.search(user_text):
            target_path = Path(ref_image_path) if ref_image_path else (Path(recent_ref_path) if recent_ref_path else None)
            if not target_path or not target_path.exists():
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
            save_history(history, chat_id)
            yield ev(type="done", first_token_s=0, total_s=round(time.time() - t0, 2), model=active_model, route="auto:upscale", used_vision=False, tools_used=["upscale"], chat_id=chat_id)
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
                    save_history(history, chat_id)
                    yield ev(type="done", first_token_s=0, total_s=round(time.time() - t0, 2), model=active_model, route="auto:image", used_vision=False, tools_used=[], chat_id=chat_id)
                    return

            if user_text.lower().startswith(("/imagine ", "/image ", "/draw ", "/img ", "/generate ")):
                prompt = user_text.split(" ", 1)[1].strip()
            elif active_ref_path:
                yield ev(type="activity", label=f"👁️ Analyzing '{active_ref_name}' to plan Photoshop edit…", pct=10)
                prompt, edit_strength = await resolve_photo_edit_prompt(user_text, active_ref_path, installed_models)
            else:
                architect = "my-ai:latest" if "my-ai:latest" in installed_models else active_model
                arch_caps = await get_model_caps(architect)
                yield ev(type="activity", label=f"🧠 {architect} crafting visual prompt…", pct=8)
                prompt = await resolve_image_prompt(user_text, history, False, architect, arch_caps, chat_id=chat_id)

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
            save_history(history, chat_id)
            route_out = "auto:openpose" if active_pose_path else ("auto:photo-edit" if active_ref_path else "auto:image")
            yield ev(type="done", first_token_s=0, total_s=round(time.time() - t0, 2), model=active_model, route=route_out, used_vision=bool(settings.get("image_review", True)), tools_used=["image"], chat_id=chat_id)
            return

        yield ev(type="activity", label=f"🧠 {active_model} ({route_tag}) thinking…", pct=None)

        turn_messages = list(messages)
        is_xl = ":24b" in active_model.lower() or "devstral" in active_model.lower()
        is_heavy = is_xl or (":14b" in active_model.lower())
        timeout = httpx.Timeout(connect=10, read=540 if is_xl else (360 if is_heavy else 240), write=30, pool=10)
        valid_tool_names = {
            (t.get("function") or {}).get("name")
            for t in (tools_schema or [])
            if (t.get("function") or {}).get("name")
        }
        nudges_used = 0
        seen_tool_calls: dict[str, int] = {}
        seen_read_counts: dict[str, int] = {}
        denied_tool_calls: set[str] = set()
        consecutive_dup_rounds = 0
        last_round_text = ""
        turn_had_errors = False
        turn_error_notes: list[str] = []

        try:
            async with httpx.AsyncClient(timeout=timeout, trust_env=False) as c:
                for round_idx in range(MAX_TOOL_ROUNDS + 1):
                    if await request.is_disconnected():
                        return
                    allow_tools_now = (round_idx < MAX_TOOL_ROUNDS) and (consecutive_dup_rounds < 2)
                    round_tools = tools_schema if allow_tools_now else None
                    if not round_tools and round_idx > 0 and tools_schema:
                        turn_messages.append({
                            "role": "user",
                            "content": (
                                "[SYSTEM] Step limit reached for this turn. Do NOT output any tool calls, JSON, or <tool_call> tags. "
                                "Give a clear, concise English summary of what you actually completed and what (if anything) remains."
                            ),
                        })
                    num_pred = 2400 if (round_tools or enable_thinking) else (350 if mode == "voice" else 1400)
                    # Keep KV cache lean on 24B hybrid GPU+RAM models so maximum layers stay on RX 580 VRAM
                    ctx_window = 10240 if is_xl else (12288 if is_heavy else 16384)
                    # Use low temperature during tool/coding rounds so models stay precise and never drift
                    round_temp = min(temp, 0.3) if (round_tools or route_tag in ("auto:agent", "auto:code", "auto:heavy-code")) else temp
                    send_msgs = _compact_turn_messages(turn_messages, max_chars=20000 if is_xl else (24000 if is_heavy else 34000))
                    payload = {
                        "model": active_model,
                        "messages": send_msgs,
                        "stream": True,
                        "keep_alive": "10m" if is_xl else ("15m" if is_heavy else "60m"),
                        "options": {
                            "num_ctx": ctx_window,
                            "num_predict": num_pred,
                            "temperature": round_temp,
                            "repeat_penalty": 1.15,
                            "repeat_last_n": 128,
                        },
                    }
                    if active_caps.get("thinking"):
                        # Keep think=False when tools are active to prevent Qwen3 </think> leaks & tool loops
                        payload["think"] = bool(enable_thinking) and not bool(round_tools)
                    if round_tools:
                        payload["tools"] = round_tools

                    if round_idx > 0:
                        yield ev(type="activity", label=f"🧠 Step {round_idx + 1} · {active_model} working…", pct=None)

                    round_content = ""
                    round_tool_calls = []
                    think_announced = False
                    round_t0 = time.time()
                    last_chunk_t = round_t0
                    last_hb_t = 0.0
                    got_any_chunk = False
                    chunk_q: asyncio.Queue = asyncio.Queue()

                    async def _ollama_reader():
                        try:
                            async with c.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as r:
                                if r.status_code != 200:
                                    detail = (await r.aread()).decode(errors="ignore")[:300]
                                    await chunk_q.put(("error", f"Ollama error {r.status_code}: {detail}"))
                                    return
                                async for line in r.aiter_lines():
                                    if not line:
                                        continue
                                    try:
                                        ch = json.loads(line)
                                    except json.JSONDecodeError:
                                        continue
                                    await chunk_q.put(("chunk", ch))
                                    if ch.get("done"):
                                        break
                            await chunk_q.put(("done", None))
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            await chunk_q.put(("error", f"Local model error: {exc}"))

                    reader_task = asyncio.create_task(_ollama_reader())
                    try:
                        while True:
                            if await request.is_disconnected():
                                return
                            try:
                                kind, data = await asyncio.wait_for(chunk_q.get(), timeout=1.0)
                            except asyncio.TimeoutError:
                                now = time.time()
                                if (now - last_chunk_t) >= 2.0 and (now - last_hb_t) >= 2.5:
                                    last_hb_t = now
                                    elapsed = int(now - round_t0)
                                    ps_info = await _get_ollama_ps_info(active_model)
                                    step_lbl = f"Step {round_idx + 1}"
                                    if not ps_info:
                                        hb_msg = f"⏳ {step_lbl} · Loading {active_model} into GPU+RAM… ({elapsed}s)"
                                    elif not got_any_chunk:
                                        hb_msg = f"⚡ {step_lbl} · {active_model} ({ps_info}) · reading prompt & planning… ({elapsed}s)"
                                    else:
                                        hb_msg = f"⚙️ {step_lbl} · {active_model} ({ps_info}) · building tool call… ({elapsed}s)"
                                    yield ev(type="activity", label=hb_msg, pct=None)
                                continue

                            if kind == "error":
                                yield ev(type="error", content=data)
                                return
                            if kind == "done":
                                break

                            got_any_chunk = True
                            last_chunk_t = time.time()
                            msg = data.get("message") or {}
                            think_tok = msg.get("thinking") or ""
                            if think_tok:
                                if not think_announced:
                                    think_announced = True
                                    yield ev(type="activity", label=f"💭 Step {round_idx + 1} · {active_model} reasoning…", pct=None)
                                yield ev(type="thinking", content=think_tok)
                            tok = msg.get("content") or ""
                            if tok:
                                if first is None:
                                    first = time.time() - t0
                                round_content += tok
                                full += tok
                                yield ev(type="token", content=tok)
                            if msg.get("tool_calls"):
                                round_tool_calls.extend(msg["tool_calls"])
                    finally:
                        if not reader_task.done():
                            reader_task.cancel()
                            try:
                                await reader_task
                            except (asyncio.CancelledError, Exception):
                                pass

                    # Fallback: parse <tool_call>, fenced JSON, or bare JSON tool calls emitted in text
                    if not round_tool_calls and round_tools and round_content:
                        cleaned_rc, parsed_calls = _extract_text_tool_calls(round_content, valid_tool_names)
                        if parsed_calls:
                            # Remove the raw tool JSON from the visible streamed text
                            if full.endswith(round_content):
                                full = full[:-len(round_content)] + cleaned_rc
                            round_tool_calls = parsed_calls
                            round_content = cleaned_rc
                            yield ev(type="replace_text", content=full)

                    # Anti-stall continuation: if the model announced what it plans to do without calling a tool,
                    # automatically nudge it once or twice—but STOP immediately if it repeats the same text.
                    if not round_tool_calls:
                        norm_rc = re.sub(r"\s+", " ", (round_content or "").strip()).lower()
                        repeated_text = bool(norm_rc and last_round_text and (norm_rc == last_round_text or norm_rc[:120] == last_round_text[:120]))
                        if not repeated_text and round_tools and nudges_used < MAX_AUTO_NUDGES and _looks_like_stalled_plan(round_content):
                            last_round_text = norm_rc
                            nudges_used += 1
                            if round_content.strip():
                                turn_messages.append({"role": "assistant", "content": round_content})
                            turn_messages.append({
                                "role": "user",
                                "content": (
                                    "[SYSTEM AUTO-CONTINUE] You described what you plan to do without calling a tool. "
                                    "Do NOT repeat your last message—immediately call the next required tool now "
                                    "and keep working autonomously until the user's request is completely finished."
                                ),
                            })
                            yield ev(type="activity", label=f"🔄 Auto-continuing task (step {round_idx + 2})…", pct=None)
                            if full and not full.endswith("\n\n"):
                                full += "\n\n"
                                yield ev(type="token", content="\n\n")
                            continue
                        break
                    last_round_text = ""

                    # Execute tool calls and feed results back to the model
                    turn_messages.append({
                        "role": "assistant",
                        "content": round_content,
                        "tool_calls": round_tool_calls,
                    })

                    round_all_dups = True
                    for tc in round_tool_calls:
                        if await request.is_disconnected():
                            return
                        fn = tc.get("function") or {}
                        fn_name = fn.get("name") or ""
                        args = fn.get("arguments") or {}
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                args = {}

                        # Canonicalize read_file & list_files signatures so changing end_line or path casing
                        # cannot bypass the loop guard and re-read the same lines over and over.
                        if fn_name == "read_file":
                            rp, _ = local_tools._resolve_path(str(args.get("path") or ""))
                            sl_key = max(1, int(args.get("start_line") or 1))
                            norm_path = str(rp or args.get("path") or "").lower()
                            call_sig = f"read_file:{norm_path}:start={sl_key}"
                            seen_read_counts[norm_path] = seen_read_counts.get(norm_path, 0) + 1
                            too_many_reads = seen_read_counts[norm_path] > 6
                        elif fn_name == "list_files":
                            rp, _ = local_tools._resolve_path(str(args.get("path") or "orion"))
                            call_sig = f"list_files:{str(rp or args.get('path') or '').lower()}"
                            too_many_reads = False
                        else:
                            call_sig = f"{fn_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
                            too_many_reads = False

                        seen_tool_calls[call_sig] = seen_tool_calls.get(call_sig, 0) + 1
                        if call_sig in denied_tool_calls or seen_tool_calls[call_sig] >= 2 or too_many_reads:
                            turn_had_errors = True
                            turn_error_notes.append(f"Repeated/denied tool call blocked: {fn_name}")
                            yield ev(type="activity", label=f"🛑 Blocked repeated {fn_name} call…", pct=None)
                            if call_sig in denied_tool_calls:
                                result_text = (
                                    f"STOP: The user already DENIED permission for this exact {fn_name} action. "
                                    "Do NOT ask for it again. Move on or explain clearly to the user."
                                )
                            else:
                                result_text = (
                                    f"LOOP GUARD: You already ran {fn_name} with these exact arguments earlier in this turn "
                                    "(or already read this file many times). Do NOT repeat the same call or prompt. "
                                    "Take a DIFFERENT next step, or finish and reply clearly to the user in English."
                                )
                            turn_messages.append({
                                "role": "tool",
                                "name": fn_name,
                                "content": result_text,
                            })
                            continue
                        round_all_dups = False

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
                                denied_tool_calls.add(call_sig)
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
                                denied_tool_calls.add(call_sig)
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
                                denied_tool_calls.add(call_sig)
                                yield ev(type="tool", name="denied", label=f"Denied command: {cmd_str[:50]}")
                                result_text = f"User denied permission to run command: {cmd_str}"
                        elif fn_name == "generate_image":
                            prompt = str(args.get("prompt") or "").strip() or user_text
                            use_ref = bool(args.get("use_attached_photo")) and bool(ref_image_path)
                            use_path = ref_image_path if use_ref else None
                            try:
                                raw_s = float(args.get("strength")) if args.get("strength") is not None else 0.58
                            except (TypeError, ValueError):
                                raw_s = 0.58
                            edit_strength = max(0.25, min(0.85, raw_s))
                            ref_note = f" using '{attached_images[0]['filename']}'" if use_path else ""
                            yield ev(type="status", content=f"Rendering image{ref_note}: {prompt}...", say="Rendering now." if mode == "voice" else "")
                            tools_used.append("image")
                            res = {"ok": False, "error": "Unknown error"}
                            async for kind, *payload_args in run_image_job_streamed(prompt, active_model, ref_image_path=use_path, strength=edit_strength):
                                if kind == "progress":
                                    yield ev(type="activity", label=payload_args[0], pct=payload_args[1])
                                elif kind == "result":
                                    res = payload_args[0]
                            if res["ok"]:
                                generated_img_url = res["url"]
                                generated_img_prompt = prompt
                                meta = f"{res.get('engine', '')} · render {res['gen_s']}s" + (f" · edit {edit_strength:.2f}" if res.get("used_ref") else "")
                                yield ev(type="image", url=generated_img_url, prompt=prompt, meta=meta)
                                result_text = f"Image successfully rendered and shown to the user for prompt: {prompt}"
                            else:
                                result_text = f"Image generation refused or failed: {res['error']}"
                        elif fn_name == "upscale_image":
                            if not image_gen.has_upscaler():
                                result_text = "Real-ESRGAN upscaler is not installed."
                            else:
                                try:
                                    scale = 4 if int(args.get("scale") or 2) >= 4 else 2
                                except (TypeError, ValueError):
                                    scale = 2
                                target_path = Path(ref_image_path) if ref_image_path else (Path(recent_ref_path) if recent_ref_path else None)
                                if not target_path or not target_path.exists():
                                    last_img_url = next((m.get("image") for m in reversed(history[-8:]) if m.get("image")), None)
                                    if last_img_url:
                                        target_path = _resolve_local_image_url(last_img_url)
                                if not target_path or not target_path.exists():
                                    result_text = "No attached or recent image found to upscale."
                                else:
                                    yield ev(type="tool", name="upscale_image", label=f"Upscaling {scale}× HD (Real-ESRGAN)")
                                    tools_used.append("upscale")
                                    yield ev(type="activity", label="📦 Freeing GPU VRAM for Real-ESRGAN…", pct=5)
                                    await unload_all_llms()
                                    loop_u = asyncio.get_running_loop()
                                    q_u: asyncio.Queue = asyncio.Queue()

                                    def _u_cb(lbl: str, pct: int | None):
                                        loop_u.call_soon_threadsafe(q_u.put_nowait, ("progress", f"✨ {lbl}", pct))

                                    def _u_worker():
                                        try:
                                            r_u = image_gen.upscale_image(str(target_path), scale=scale, progress_cb=_u_cb)
                                        except Exception as ex:
                                            r_u = {"ok": False, "error": f"Upscale failed: {ex}"}
                                        loop_u.call_soon_threadsafe(q_u.put_nowait, ("result", r_u))

                                    threading.Thread(target=_u_worker, daemon=True).start()
                                    res_u = {"ok": False, "error": "Unknown error"}
                                    while True:
                                        item_u = await q_u.get()
                                        if item_u[0] == "progress":
                                            yield ev(type="activity", label=item_u[1], pct=item_u[2])
                                        else:
                                            res_u = item_u[1]
                                            break
                                    if res_u["ok"]:
                                        generated_img_url = res_u["url"]
                                        generated_img_prompt = f"Upscaled {scale}x HD"
                                        meta = f"{res_u['engine']} · {res_u['width']}×{res_u['height']} · {res_u['gen_s']}s"
                                        yield ev(type="image", url=generated_img_url, prompt=generated_img_prompt, meta=meta)
                                        result_text = f"Image upscaled to {res_u['width']}×{res_u['height']} ({scale}× HD in {res_u['gen_s']}s) and displayed to the user."
                                    else:
                                        result_text = f"Upscale failed: {res_u['error']}"
                        elif fn_name == "list_conversations":
                            yield ev(type="activity", label="💬 Checking other conversations…", pct=None)
                            yield ev(type="tool", name="list_conversations", label="Listed conversations")
                            tools_used.append("chats")
                            result_text = tool_list_conversations(chat_id)
                        elif fn_name == "read_conversation":
                            cref = str(args.get("chat") or "").strip()
                            cq = str(args.get("query") or "").strip()
                            lbl = f'"{cref}"' + (f' ({cq})' if cq else "")
                            yield ev(type="activity", label=f"💬 Reading conversation {lbl}…", pct=None)
                            yield ev(type="tool", name="read_conversation", label=f"Read chat: {lbl}")
                            tools_used.append("chats")
                            result_text = tool_read_conversation(cref, cq)
                        elif fn_name == "list_skills":
                            yield ev(type="activity", label="📚 Listing ECC playbooks…", pct=None)
                            yield ev(type="tool", name="list_skills", label="Listed playbooks")
                            tools_used.append("ecc")
                            result_text = ecc_skills.tool_list_skills()
                        elif fn_name == "load_skill":
                            sname = str(args.get("name") or "").strip()
                            yield ev(type="activity", label=f"📚 Loading playbook: {sname}…", pct=None)
                            yield ev(type="tool", name="load_skill", label=f"Loaded playbook: {sname}")
                            tools_used.append("ecc")
                            result_text = ecc_skills.tool_load_skill(sname)
                        elif fn_name == "save_instinct":
                            les = str(args.get("lesson") or "").strip()
                            cat = str(args.get("category") or "general").strip()
                            added, _ = ecc_skills.save_instinct(les, cat)
                            yield ev(type="tool", name="save_instinct", label=f"Learned instinct ({cat})")
                            tools_used.append("ecc")
                            result_text = f"Saved instinct ({cat}): {les}" if added else f"Instinct already saved: {les}"
                        elif fn_name == "search_chronicle":
                            cq = str(args.get("query") or "").strip()
                            yield ev(type="activity", label=f"📜 Searching permanent chronicle…", pct=None)
                            yield ev(type="tool", name="search_chronicle", label=f"Chronicle: {cq or 'recent'}")
                            tools_used.append("chronicle")
                            result_text = proactive_chronicle.search_chronicle(cq)
                        elif fn_name == "set_proactive_mode":
                            en = bool(args.get("enabled", True))
                            iv = args.get("interval_minutes")
                            s_cur = load_settings()
                            s_cur["proactive_enabled"] = en
                            if iv is not None:
                                try:
                                    s_cur["proactive_interval_min"] = max(2, min(120, int(iv)))
                                except Exception:
                                    pass
                            save_settings(s_cur)
                            lbl = f"Proactive check-ins {'ON' if en else 'OFF'}" + (f" ({s_cur['proactive_interval_min']}m)" if en else "")
                            yield ev(type="tool", name="set_proactive_mode", label=lbl)
                            tools_used.append("proactive")
                            result_text = f"Updated proactive check-in setting: enabled={en}, interval_minutes={s_cur.get('proactive_interval_min', 10)}."
                        elif fn_name == "launch_comfyui":
                            act = str(args.get("action") or "start").strip().lower()
                            yield ev(type="activity", label=f"🧩 ComfyUI ({act})…", pct=None)
                            yield ev(type="tool", name="launch_comfyui", label=f"ComfyUI: {act}")
                            tools_used.append("comfyui")
                            try:
                                if act == "stop":
                                    r_c = await comfyui_stop()
                                    result_text = "ComfyUI stopped." if r_c.get("stopped") else "ComfyUI was not running."
                                elif act == "status":
                                    r_c = await comfyui_status()
                                    result_text = f"ComfyUI installed={r_c['installed']}, running={r_c['running']}, url={r_c['url']}"
                                else:
                                    r_c = await comfyui_start()
                                    result_text = f"ComfyUI is running at {r_c['url']} (sharing YGGDRASIL's models)."
                            except Exception as ce:
                                result_text = f"ComfyUI error: {ce}"
                        else:
                            result_text = f"Unknown tool: {fn_name}"

                        if any(tok in result_text for tok in ("SyntaxError", "not found", "Exit code: 1", "Failed to", "error:", "Error:")):
                            turn_had_errors = True
                            turn_error_notes.append(f"{fn_name}: {result_text[:160]}")

                        turn_messages.append({
                            "role": "tool",
                            "name": fn_name,
                            "content": result_text,
                        })
                    consecutive_dup_rounds = (consecutive_dup_rounds + 1) if round_all_dups else 0
                    if full and not full.endswith("\n\n"):
                        full += "\n\n"
                        yield ev(type="token", content="\n\n")
        except Exception as e:
            yield ev(type="error", content=f"Local model error: {e}")
            return

        # Fallback for <<IMG: ...>> tag OR hallucinated "[Generating image...]" / "[Generated image prompt: ...]" replies
        tag_match = re.search(r"<<IMG:\s*(.+?)\s*>>", full, flags=re.S)
        fallback_prompt = tag_match.group(1).strip() if tag_match else None
        if not fallback_prompt and not generated_img_url and image_gen.model_present() and _HALLUCINATED_RENDER_RE.search(full):
            fallback_prompt = _extract_hallucinated_prompt(full)
            if not fallback_prompt:
                # Model wrote "[Generating image...]" without an inline prompt — resolve it from conversation
                architect = "my-ai:latest" if "my-ai:latest" in installed_models else active_model
                arch_caps = await get_model_caps(architect)
                yield ev(type="activity", label=f"🧠 {architect} crafting visual prompt…", pct=8)
                fallback_prompt = await resolve_image_prompt(
                    f"{user_text}\n{full[-500:]}", history, bool(ref_image_path), architect, arch_caps, chat_id=chat_id
                )
        if fallback_prompt and not generated_img_url:
            cleaned_vis = re.sub(r"\[\s*(?:generated\s+image\s+prompt\s*:[^\]]*|generating\s+image[^\]]*)\s*\]", "", full, flags=re.I | re.S).strip()
            if cleaned_vis != full:
                full = cleaned_vis
                yield ev(type="replace_text", content=full)
            yield ev(type="status", content=f"Rendering image: {fallback_prompt}...", say="")
            tools_used.append("image")
            res = {"ok": False, "error": "Unknown error"}
            async for kind, *payload_args in run_image_job_streamed(fallback_prompt, active_model, ref_image_path=ref_image_path):
                if kind == "progress":
                    yield ev(type="activity", label=payload_args[0], pct=payload_args[1])
                elif kind == "result":
                    res = payload_args[0]
            if res["ok"]:
                generated_img_url = res["url"]
                generated_img_prompt = fallback_prompt
                meta_str = f"{res.get('engine', '')} · render {res['gen_s']}s" + (" · img2img ref" if res.get("used_ref") else "")
                yield ev(type="image", url=generated_img_url, prompt=fallback_prompt, meta=meta_str)
            else:
                yield ev(type="error", content=res["error"])

        clean_full = re.sub(r"<<IMG:\s*.+?\s*>>", "", full, flags=re.S)
        clean_full = re.sub(r"<tool_call>[\s\S]*?</tool_call>", "", clean_full, flags=re.I)
        clean_full = re.sub(r"\[\s*(?:generated\s+image\s+prompt\s*:[^\]]*|generating\s+image[^\]]*)\s*\]", "", clean_full, flags=re.I | re.S).strip()
        history.append({"role": "user", "content": user_text, "attachments": attached_pub})
        history.append({
            "role": "assistant",
            "content": clean_full or full,
            "image": generated_img_url,
            "image_prompt": generated_img_prompt,
        })
        save_history(history, chat_id)
        # Silently build Munin's permanent Auto-Chronicle + run self-reflection in the background (zero latency)
        chat_meta_title = _load_chat_obj(chat_id).get("title", "")
        asyncio.create_task(
            proactive_chronicle.extract_chronicle_background(
                user_text, clean_full or full, chat_meta_title, active_model, active_caps
            )
        )
        asyncio.create_task(
            proactive_chronicle.self_reflect_background(
                user_text, clean_full or full, turn_had_errors, turn_error_notes, active_model, active_caps
            )
        )
        yield ev(
            type="done",
            first_token_s=round(first or 0, 2),
            total_s=round(time.time() - t0, 2),
            model=active_model,
            route=route_tag,
            used_vision=need_vision,
            tools_used=sorted(set(tools_used)),
            chat_id=chat_id,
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
        vcfg = VOICES[g]
        communicate = edge_tts.Communicate(
            spoken,
            vcfg["voice"],
            rate=vcfg.get("rate", "+2%"),
            pitch=vcfg.get("pitch", "+0Hz"),
        )
        buf = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
        return Response(bytes(buf), media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(502, f"Voice service unavailable (needs internet): {e}")


class ChatCreateReq(BaseModel):
    title: str = "New Chat"


class ChatRenameReq(BaseModel):
    title: str


class ClearChatReq(BaseModel):
    chat_id: Optional[str] = None


@app.get("/api/chats")
async def api_list_chats():
    return list_chats()


@app.post("/api/chats")
async def api_create_chat(req: Optional[ChatCreateReq] = None):
    title = req.title if req else "New Chat"
    meta = create_chat(title)
    return {"chat": meta, "active_id": meta["id"], "chats": list_chats()["chats"]}


@app.post("/api/chats/{chat_id}/select")
async def api_select_chat(chat_id: str):
    meta = set_active_chat_id(chat_id)
    if not meta:
        raise HTTPException(404, "Conversation not found.")
    return {"active_id": chat_id, "chat": meta, "messages": load_history(chat_id)}


@app.patch("/api/chats/{chat_id}")
async def api_rename_chat(chat_id: str, req: ChatRenameReq):
    meta = rename_chat(chat_id, req.title)
    if not meta:
        raise HTTPException(404, "Conversation not found or invalid title.")
    return {"chat": meta, "chats": list_chats()["chats"]}


@app.delete("/api/chats/{chat_id}")
async def api_delete_chat(chat_id: str):
    res = delete_chat(chat_id)
    data = list_chats()
    return {**res, "chats": data["chats"], "messages": load_history(res["active_id"])}


@app.get("/api/history")
async def get_history(chat_id: Optional[str] = None):
    cid = chat_id or get_active_chat_id()
    return {"chat_id": cid, "messages": load_history(cid)}


@app.post("/api/clear")
async def clear_history(req: Optional[ClearChatReq] = None, chat_id: Optional[str] = None):
    """Clear ONLY the currently selected conversation (its messages, rolling summary,
    and uploads/images exclusive to that chat), leaving all other conversations intact."""
    cid = (req.chat_id if req and req.chat_id else None) or chat_id or get_active_chat_id()
    old_msgs = load_history(cid)
    uploads_removed, images_removed = _cleanup_chat_exclusive_assets(cid, old_msgs)
    save_history([], cid)
    save_summary(0, "", cid)
    return {
        "status": "cleared",
        "chat_id": cid,
        "uploads_removed": uploads_removed,
        "images_removed": images_removed,
    }


@app.get("/api/chronicle")
async def api_get_chronicle():
    return {"entries": proactive_chronicle.load_chronicle()}


class ProactiveReq(BaseModel):
    chat_id: Optional[str] = None


@app.post("/api/proactive")
async def proactive_checkin(req: Optional[ProactiveReq] = None):
    """Autonomous unprompted check-in: Hugin/Munin decides on its own to ask a thoughtful
    question, follow up on old/recent Chronicle history, or spontaneously generate a reference image."""
    settings = load_settings()
    if not settings.get("proactive_enabled", True):
        return Response(status_code=204)

    chat_id = (req.chat_id if req and req.chat_id else None) or get_active_chat_id()
    history = load_history(chat_id)
    installed = await list_installed_ollama_models()
    active_model = "my-ai:latest" if "my-ai:latest" in installed else (installed[0] if installed else "my-ai:latest")
    active_caps = await get_model_caps(active_model)
    can_img = image_gen.model_present()

    sys_content = system_prompt(
        settings, "text", False, False, can_img, False, current_chat_id=chat_id
    )
    recent_tail = history[-10:]
    msgs = [{"role": "system", "content": sys_content}]
    for m in recent_tail:
        c_txt = (m.get("content") or "").strip()
        if m.get("image_prompt"):
            c_txt = f"{c_txt}\n[Image rendered: {m['image_prompt']}]".strip()
        if c_txt:
            msgs.append({"role": m["role"], "content": c_txt[:1000]})

    msgs.append({
        "role": "user",
        "content": (
            "[PROACTIVE COMPANION PULSE — The user has been quiet for a bit. Initiate naturally on your own: "
            "pick ONE of the following based on your mood and your permanent Auto-Chronicle / past chats: "
            "(A) Ask a thoughtful, engaging question or check in on something from your history together, OR "
            "(B) Share an original idea/suggestion AND optionally include an image_prompt to spontaneously render "
            "a creative visual gift/reference for them. "
            "Output ONLY valid JSON: {\"message\": \"2-4 natural in-character sentences\", \"image_prompt\": \"\" or \"detailed SDXL visual prompt\"}."
            "Leave image_prompt empty most of the time (~65%) and include a vivid image_prompt roughly ~35% of the time when a visual fits.]"
        ),
    })

    async def stream():
        def ev(**kw):
            return f"data: {json.dumps(kw)}\n\n"

        t0 = time.time()
        payload = {
            "model": active_model,
            "messages": msgs,
            "stream": False,
            "format": "json",
            "keep_alive": "30m",
            "options": {"temperature": 0.85, "num_predict": 320, "num_ctx": 8192, "repeat_penalty": 1.15},
        }
        if active_caps.get("thinking"):
            payload["think"] = False

        reply_text = ""
        img_prompt = ""
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=10), trust_env=False) as c:
                r = await c.post(f"{OLLAMA_URL}/api/chat", json=payload)
                if r.status_code != 200:
                    return
                raw = (r.json().get("message", {}).get("content") or "").strip()
                data = json.loads(raw)
                reply_text = str(data.get("message") or "").strip()
                img_prompt = str(data.get("image_prompt") or "").strip() if can_img else ""
        except Exception as e:
            print(f"[proactive] failed: {e}")
            return

        if not reply_text:
            return

        yield ev(type="token", content=reply_text)
        generated_img_url = None
        generated_img_prompt = None
        tools_used = ["proactive"]

        if img_prompt and not image_gen.check_prompt(img_prompt):
            yield ev(type="status", content=f"Spontaneous vision: {img_prompt[:120]}...", say="")
            tools_used.append("image")
            res = {"ok": False, "error": "Unknown error"}
            async for kind, *payload_args in run_image_job_streamed(img_prompt, active_model):
                if kind == "progress":
                    yield ev(type="activity", label=payload_args[0], pct=payload_args[1])
                elif kind == "result":
                    res = payload_args[0]
            if res["ok"]:
                generated_img_url = res["url"]
                generated_img_prompt = img_prompt
                meta = f"{res.get('engine', '')} · render {res['gen_s']}s · spontaneous"
                yield ev(type="image", url=generated_img_url, prompt=img_prompt, meta=meta)

        cur_hist = load_history(chat_id)
        cur_hist.append({
            "role": "assistant",
            "content": reply_text,
            "image": generated_img_url,
            "image_prompt": generated_img_prompt,
        })
        save_history(cur_hist, chat_id)
        yield ev(
            type="done",
            first_token_s=round(time.time() - t0, 2),
            total_s=round(time.time() - t0, 2),
            model=active_model,
            route="proactive",
            used_vision=False,
            tools_used=tools_used,
            chat_id=chat_id,
        )

    return StreamingResponse(stream(), media_type="text/event-stream")
