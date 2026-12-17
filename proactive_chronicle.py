"""
Munin's Permanent Auto-Chronicle & Proactive Companion Tools for YGGDRASIL AI.

1. Permanent Auto-Chronicle (`data/chronicle.json`):
   - Automatically extracts durable facts, events, people, projects, stories, and preferences
     from conversations in the background (zero expiration — remembers regardless of age).
   - Provides `search_chronicle(query)` so Hugin & Munin can recall arbitrarily old history.
2. Conversational Proactive Controls:
   - `set_proactive_mode(enabled, interval_minutes)` lets the user turn unprompted check-ins
     on/off or adjust frequency simply by telling the LLM in chat (zero UI button clutter).
"""
import datetime
import json
import re
import threading
import time
from pathlib import Path
from typing import Optional

import httpx

import ecc_skills

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHRONICLE_FILE = DATA_DIR / "chronicle.json"
OLLAMA_URL = "http://127.0.0.1:11434"

_chronicle_lock = threading.Lock()


def load_chronicle() -> list[dict]:
    with _chronicle_lock:
        if CHRONICLE_FILE.exists():
            try:
                data = json.loads(CHRONICLE_FILE.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return [x for x in data if isinstance(x, dict) and str(x.get("fact") or "").strip()]
            except Exception:
                pass
        return []


def append_chronicle_entries(entries: list[dict], source_chat: str = "") -> int:
    """Append new deduplicated permanent history entries (never truncated by age)."""
    if not entries:
        return 0
    added = 0
    now_iso = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    with _chronicle_lock:
        existing = []
        if CHRONICLE_FILE.exists():
            try:
                raw = json.loads(CHRONICLE_FILE.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    existing = raw
            except Exception:
                pass
        seen = {re.sub(r"\W+", " ", str(e.get("fact", "")).lower()).strip() for e in existing}
        for item in entries:
            fact = re.sub(r"\s+", " ", str(item.get("fact") or "").strip())[:260]
            topic = re.sub(r"[^a-zA-Z0-9_\- ]", "", str(item.get("topic") or "general").strip().lower())[:32] or "general"
            if len(fact) < 8:
                continue
            norm = re.sub(r"\W+", " ", fact.lower()).strip()
            if norm in seen:
                continue
            seen.add(norm)
            existing.append({
                "fact": fact,
                "topic": topic,
                "date": now_iso,
                "ts": round(time.time(), 1),
                "chat": source_chat[:60],
            })
            added += 1
        if added:
            CHRONICLE_FILE.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return added


def search_chronicle(query: str = "", limit: int = 25) -> str:
    """Search Munin's entire permanent history archive regardless of age."""
    items = load_chronicle()
    if not items:
        return "The permanent chronicle is empty so far (it builds automatically as we talk)."
    q = (query or "").strip().lower()
    if not q:
        chosen = items[-limit:]
        header = f"Munin's Permanent Chronicle ({len(items)} total memories; showing latest {len(chosen)}):"
    else:
        terms = [t for t in re.split(r"\s+", q) if len(t) >= 2]
        scored = []
        for it in items:
            hay = f"{it.get('topic', '')} {it.get('fact', '')} {it.get('chat', '')}".lower()
            score = sum(1 for t in terms if t in hay)
            if score > 0:
                scored.append((score, it.get("ts", 0), it))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        chosen = [x[2] for x in scored[:limit]]
        if not chosen:
            return f"No chronicle entries matched '{query}'. Total permanent memories stored: {len(items)}."
        header = f"Chronicle matches for '{query}' ({len(chosen)} of {len(items)} total memories):"

    lines = [f"- [{it.get('date', '')} · {it.get('topic', 'general')}] {it['fact']}" for it in chosen]
    return header + "\n" + "\n".join(lines)


def format_chronicle_for_prompt(max_items: int = 18) -> str:
    """Compact permanent history digest injected into system prompt (oldest anchor + latest memories)."""
    items = load_chronicle()
    if not items:
        return ""
    if len(items) <= max_items:
        selected = items
    else:
        # Keep earliest foundational memories + most recent memories; older middle is searchable via search_chronicle
        selected = items[:5] + items[-(max_items - 5):]
    lines = [f"- ({it.get('date', '')[:10]} · {it.get('topic', 'general')}) {it['fact']}" for it in selected]
    extra = f" ({len(items)} total memories — call search_chronicle(query) to recall any older memory)" if len(items) > max_items else ""
    return f"\nPermanent Auto-Chronicle of your history with the user{extra}:\n" + "\n".join(lines)


async def extract_chronicle_background(user_text: str, assistant_text: str,
                                       chat_title: str, model: str, caps: dict) -> None:
    """Silently distill lasting facts/events/preferences from a turn into data/chronicle.json."""
    u = (user_text or "").strip()
    a = (assistant_text or "").strip()
    if len(u) < 12 or u.startswith("/"):
        return
    sys_msg = (
        "Extract 0 to 3 durable, standalone historical facts worth remembering forever about the user, "
        "their life, people they talk about, projects, preferences, feelings, or creative ideas from this exchange. "
        "Skip trivial greetings or one-off throwaway chatter. "
        "Output ONLY valid JSON: {\"entries\": [{\"topic\": \"personal|project|people|preference|creative\", \"fact\": \"...\"}]}."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"User: {u[:1200]}\nAssistant: {a[:1200]}"},
        ],
        "stream": False,
        "format": "json",
        "keep_alive": "15m",
        "options": {"temperature": 0.1, "num_predict": 220, "num_ctx": 4096},
    }
    if caps.get("thinking"):
        payload["think"] = False
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(45, connect=8), trust_env=False) as c:
            r = await c.post(f"{OLLAMA_URL}/api/chat", json=payload)
            if r.status_code == 200:
                raw = r.json().get("message", {}).get("content", "{}")
                data = json.loads(raw)
                entries = data.get("entries") or []
                if isinstance(entries, list) and entries:
                    append_chronicle_entries(entries, source_chat=chat_title)
    except Exception:
        pass


_USER_CORRECTION_RE = re.compile(
    r"\b(no[,!.\s]|wrong|stop\s+doing|don'?t\s+do|do\s+not\s+do|actually[,!.\s]|"
    r"you\s+(?:forgot|missed|didn'?t|failed|keep)|instead\s+of|that'?s\s+not|"
    r"next\s+time|remember\s+to|always\s+do|never\s+do)\b",
    re.I,
)


async def self_reflect_background(user_text: str, assistant_text: str,
                                  had_errors: bool, error_notes: list[str],
                                  model: str, caps: dict) -> None:
    """Automatic background self-reflection: when a turn had a tool error, loop-guard hit,
    or user correction, distill a reusable self-improvement rule into data/instincts.json."""
    u = (user_text or "").strip()
    if not had_errors and not _USER_CORRECTION_RE.search(u):
        return
    notes = "\n".join(error_notes[-6:]) if error_notes else "User corrected or steered the assistant."
    sys_msg = (
        "You are an AI self-reflection critic. Review what went wrong or what the user corrected in this turn. "
        "If there is a clear, reusable lesson for future turns (e.g. a preference, coding rule, or mistake to avoid), "
        "write ONE concise, actionable rule (under 180 chars). If nothing reusable applies, return empty string. "
        "Output ONLY valid JSON: {\"lesson\": \"...\", \"category\": \"self-reflection\"}."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"User said: {u[:900]}\nAssistant replied: {(assistant_text or '')[:900]}\nSignals: {notes[:600]}"},
        ],
        "stream": False,
        "format": "json",
        "keep_alive": "15m",
        "options": {"temperature": 0.1, "num_predict": 140, "num_ctx": 4096},
    }
    if caps.get("thinking"):
        payload["think"] = False
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(45, connect=8), trust_env=False) as c:
            r = await c.post(f"{OLLAMA_URL}/api/chat", json=payload)
            if r.status_code == 200:
                data = json.loads(r.json().get("message", {}).get("content", "{}"))
                lesson = str(data.get("lesson") or "").strip()
                cat = str(data.get("category") or "self-reflection").strip()
                if len(lesson) >= 12:
                    ecc_skills.save_instinct(lesson, category=cat)
    except Exception:
        pass


def build_proactive_tool_schemas() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "search_chronicle",
                "description": (
                    "Search Munin's permanent Auto-Chronicle of everything learned across all past conversations "
                    "with the user, regardless of how old the information is. Pass empty query to see recent memories."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Keyword, person, project, or topic to recall (or empty for recent memories)."}
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "set_proactive_mode",
                "description": (
                    "Turn YGGDRASIL's automatic unprompted check-ins and spontaneous image generation ON or OFF, "
                    "or change how many minutes of idle time before reaching out. Call this immediately whenever the user "
                    "asks you to stop messaging on your own, quiet down, reach out less/more often, or turn proactive check-ins back on."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "enabled": {"type": "boolean", "description": "True to allow unprompted check-ins/images, False to turn them off."},
                        "interval_minutes": {"type": "integer", "description": "Optional idle minutes between proactive check-ins (2 to 120)."},
                    },
                    "required": ["enabled"],
                },
            },
        },
    ]
