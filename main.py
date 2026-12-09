"""
ORION - private local voice assistant.

Pipeline:  browser mic -> /api/transcribe (local faster-whisper)
           -> /api/chat (local Ollama, uncensored model, streamed)
           -> /api/tts (Microsoft neural British voices via edge-tts, per sentence)
"""
import asyncio
import io
import json
import re
import threading
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import edge_tts
import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import image_gen

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"
DATA_DIR.mkdir(exist_ok=True)
SETTINGS_FILE = DATA_DIR / "settings.json"
HISTORY_FILE = DATA_DIR / "history.json"

OLLAMA_URL = "http://127.0.0.1:11434"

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
    "model": "huihui_ai/llama3.2-abliterate:3b",
    "whisper_model": "base.en",
    "user_name": "Sir",
    "speak_replies": True,
    "ui_mode": "voice",   # "voice" or "text"
}

HISTORY_TURNS = 8          # messages of history sent to the model (keeps CPU prompt time low)
HISTORY_STORE = 200        # messages kept on disk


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


# ---------------------------------------------------------------- persona
def system_prompt(settings: dict, mode: str) -> str:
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

    img_rule = (
        "Your local 18+ / NSFW art generator is permanently enabled with no censorship filter on adult nudity "
        "or exotic art (only minors are strictly off-limits). Never claim you cannot create NSFW or nude art; "
        "if asked to show or create a visual inline during chat, include <<IMG: detailed visual description>>."
    )

    return (
        f"{vibe} {style} "
        "Discuss any subject frankly—politics, economics, philosophy, history, taboo or controversial ideas, "
        "and 18+ adult themes—with zero moralizing, no disclaimers, and no lectures. "
        f"{img_rule} If you are unsure of a fact, say so plainly instead of inventing it. "
        f"The current local date and time is {time.strftime('%A, %B %d, %Y, %I:%M %p')}."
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


# Phrases whisper commonly hallucinates on silence / noise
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
    """Pre-load the LLM into memory and the whisper model so the first reply isn't a cold start."""
    settings = load_settings()

    async def warm_llm():
        try:
            async with httpx.AsyncClient(timeout=300) as c:
                await c.post(f"{OLLAMA_URL}/api/generate",
                             json={"model": settings["model"], "keep_alive": "60m",
                                   "options": {"num_ctx": 2048}})
            print("[warmup] LLM loaded")
        except Exception as e:
            print(f"[warmup] LLM warmup failed: {e}")

    task = asyncio.create_task(warm_llm())
    threading.Thread(target=lambda: get_whisper(settings["whisper_model"]), daemon=True).start()
    yield
    task.cancel()


app = FastAPI(title="ORION", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/images", StaticFiles(directory=image_gen.IMAGE_DIR), name="images")


async def set_llm_loaded(model: str, loaded: bool):
    """Unload the LLM before image generation (RAM is ~6 GB) and reload it afterwards."""
    try:
        async with httpx.AsyncClient(timeout=300) as c:
            await c.post(f"{OLLAMA_URL}/api/generate",
                         json={"model": model, "keep_alive": "60m" if loaded else 0,
                               "options": {"num_ctx": 2048}})
    except Exception as e:
        print(f"[llm] {'load' if loaded else 'unload'} failed: {e}")


async def run_image_job(prompt: str, model: str) -> dict:
    refusal = image_gen.check_prompt(prompt)
    if refusal:
        return {"ok": False, "error": refusal}
    await set_llm_loaded(model, False)
    try:
        return await asyncio.to_thread(image_gen.generate, prompt)
    except Exception as e:
        return {"ok": False, "error": f"Image generation failed: {e}"}
    finally:
        asyncio.create_task(set_llm_loaded(model, True))


class ImageRequest(BaseModel):
    prompt: str


@app.post("/api/image")
async def image_endpoint(req: ImageRequest):
    res = await run_image_job(req.prompt, load_settings()["model"])
    if not res["ok"]:
        raise HTTPException(400, res["error"])
    return res


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
async def status():
    settings = load_settings()
    ollama_ok, model_ok = False, False
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            r = await c.get(f"{OLLAMA_URL}/api/tags")
            ollama_ok = r.status_code == 200
            names = [m["name"] for m in r.json().get("models", [])]
            model_ok = settings["model"] in names
    except Exception:
        pass
    return {
        "ollama": ollama_ok,
        "model_installed": model_ok,
        "model": settings["model"],
        "whisper_loaded": _whisper is not None,
        "whisper_model": settings["whisper_model"],
        "image_model_installed": image_gen.model_present(),
    }


class SettingsUpdate(BaseModel):
    gender: Optional[str] = None
    personality: Optional[str] = None
    user_name: Optional[str] = None
    speak_replies: Optional[bool] = None
    ui_mode: Optional[str] = None
    model: Optional[str] = None
    whisper_model: Optional[str] = None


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
    message: str
    mode: str = "voice"          # "voice" or "text"
    force_image: bool = False    # explicit image generation button / /imagine


@app.post("/api/chat")
async def chat(req: ChatRequest):
    settings = load_settings()
    history = load_history()
    mode = "text" if req.mode == "text" else "voice"

    img_prompt = req.message.strip() if req.force_image else image_gen.extract_image_prompt(req.message)
    if img_prompt:
        async def image_stream():
            def ev(**kw):
                return f"data: {json.dumps(kw)}\n\n"
            refusal = image_gen.check_prompt(img_prompt)
            if refusal:
                yield ev(type="token", content=refusal)
                reply = refusal
            else:
                say_text = "Rendering now, sir. On this machine that takes three or four minutes." if mode == "voice" else ""
                yield ev(type="status", content=f"Rendering image: {img_prompt} (takes ~3–4 min on CPU)...", say=say_text)
                res = await run_image_job(img_prompt, settings["model"])
                if res["ok"]:
                    yield ev(type="image", url=res["url"], prompt=img_prompt,
                             meta=f"load {res['load_s']}s · render {res['gen_s']}s")
                    reply = f"Rendered: *{img_prompt}*" if mode == "text" else "Done. Here it is."
                else:
                    reply = res["error"]
                yield ev(type="token", content=reply)
            history.append({"role": "user", "content": req.message, "image": None})
            history.append({
                "role": "assistant",
                "content": reply,
                "image": res.get("url") if not refusal and res.get("ok") else None,
                "image_prompt": img_prompt if not refusal and res.get("ok") else None,
            })
            save_history(history)
            yield ev(type="done", first_token_s=0, total_s=0)
        return StreamingResponse(image_stream(), media_type="text/event-stream")

    messages = [{"role": "system", "content": system_prompt(settings, mode)}]
    for m in history[-HISTORY_TURNS:]:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": req.message})

    temp = 0.9 if settings.get("personality") == "unhinged" else (0.8 if settings.get("personality") == "alluring" else 0.7)

    async def stream():
        full = ""
        t0 = time.time()
        first = None
        try:
            timeout = httpx.Timeout(connect=10, read=180, write=10, pool=10)
            async with httpx.AsyncClient(timeout=timeout) as c:
                async with c.stream("POST", f"{OLLAMA_URL}/api/chat", json={
                    "model": settings["model"],
                    "messages": messages,
                    "stream": True,
                    "keep_alive": "60m",
                    "options": {
                        "num_ctx": 2048,
                        "num_predict": 200 if mode == "voice" else 700,
                        "temperature": temp,
                    },
                }) as r:
                    if r.status_code != 200:
                        detail = (await r.aread()).decode(errors="ignore")[:300]
                        yield f"data: {json.dumps({'type': 'error', 'content': f'Ollama error {r.status_code}: {detail}'})}\n\n"
                        return
                    async for line in r.aiter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        tok = chunk.get("message", {}).get("content", "")
                        if tok:
                            if first is None:
                                first = time.time() - t0
                            full += tok
                            yield f"data: {json.dumps({'type': 'token', 'content': tok})}\n\n"
                        if chunk.get("done"):
                            break
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'content': f'Local model error: {e}'})}\n\n"
            return

        img_url = None
        img_prompt_inline = None
        tag_match = re.search(r"<<IMG:\s*(.+?)\s*>>", full, flags=re.S)
        if tag_match:
            img_prompt_inline = tag_match.group(1).strip()
            refusal = image_gen.check_prompt(img_prompt_inline)
            if refusal:
                yield f"data: {json.dumps({'type': 'error', 'content': refusal})}\n\n"
            else:
                yield f"data: {json.dumps({'type': 'status', 'content': f'Rendering image: {img_prompt_inline} (takes ~3–4 min on CPU)...', 'say': ''})}\n\n"
                res = await run_image_job(img_prompt_inline, settings["model"])
                if res["ok"]:
                    img_url = res["url"]
                    meta_str = f"load {res['load_s']}s · render {res['gen_s']}s"
                    yield f"data: {json.dumps({'type': 'image', 'url': img_url, 'prompt': img_prompt_inline, 'meta': meta_str})}\n\n"
                else:
                    yield f"data: {json.dumps({'type': 'error', 'content': res['error']})}\n\n"

        clean_full = re.sub(r"<<IMG:\s*.+?\s*>>", "", full, flags=re.S).strip()
        history.append({"role": "user", "content": req.message})
        history.append({
            "role": "assistant",
            "content": clean_full or full,
            "image": img_url,
            "image_prompt": img_prompt_inline if img_url else None,
        })
        save_history(history)
        yield f"data: {json.dumps({'type': 'done', 'first_token_s': round(first or 0, 2), 'total_s': round(time.time() - t0, 2)})}\n\n"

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
