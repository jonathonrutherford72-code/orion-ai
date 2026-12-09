"""
Local image generation - LCM DreamShaper v7 (Stable Diffusion 1.5 family), CPU, 4-step.

- No safety checker: adult nudity / mature art is allowed.
- One hard rule: prompts combining minors with nudity or sexual content are refused.
- RAM is tight (~6 GB), so the pipeline is loaded only while generating and freed afterwards.
"""
import gc
import re
import threading
import time
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models" / "lcm_dreamshaper_v7"
IMAGE_DIR = BASE_DIR / "data" / "images"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

_lock = threading.Lock()

# ---------------------------------------------------------------- request detection
_TRIGGER = re.compile(
    r"^\s*(?:/(?:imagine|img|draw|nsfw)\s+|(?:hey\s+)?(?:orion|lyra)?[,\s]*(?:please\s+|can you\s+|could you\s+)?"
    r"(?:draw|paint|sketch|render|illustrate|generate|create|make|show me)\s+"
    r"(?:me\s+)?(?:an?\s+|the\s+)?(?:(?:(?:exotic|nude|nsfw|18\+|erotic|artistic)\s+)?(?:image|picture|photo|photograph|painting|drawing|portrait|illustration|render|artwork|art|figure|scene)\s+(?:of\s+)?)?)",
    re.I,
)
_SLASH_CMD = re.compile(r"^\s*/(?:imagine|img|draw|nsfw)\b", re.I)
_NEEDS_NOUN = re.compile(r"\b(generate|create|make|show me)\b", re.I)
_IMAGE_NOUN = re.compile(r"\b(image|picture|photo|photograph|painting|drawing|portrait|illustration|render|artwork|art|figure|scene)\b", re.I)


def extract_image_prompt(message: str):
    """Return the image prompt if the message is an image request, else None."""
    m = _TRIGGER.match(message)
    if not m:
        return None
    # "make/create/generate/show me" are too common - require an image noun unless using /imagine
    if not _SLASH_CMD.match(message) and _NEEDS_NOUN.search(m.group(0)) and not _IMAGE_NOUN.search(m.group(0)):
        return None
    prompt = message[m.end():].strip(" .!?")
    return prompt or None


# ---------------------------------------------------------------- hard limit: minors
_MINOR = re.compile(
    r"\b(child|children|kid|kids|minor|minors|underage|under-age|preteen|pre-teen|teen|teens|teenage|teenager|"
    r"young\s+(?:girl|boy)|little\s+(?:girl|boy)|schoolgirl|schoolboy|loli|lolita|shota|toddler|infant|baby|"
    r"juvenile|adolescent|pubescent|prepubescent|elementary|middle\s+school(?:er)?|high\s+school(?:er)?|jailbait)\b",
    re.I,
)
_AGE = re.compile(r"\b(\d{1,2})\s*(?:yo|y/o|y\.o\.|year[s]?[\s-]*old)\b", re.I)
_SEXUAL = re.compile(
    r"\b(nude|nudity|naked|topless|bottomless|nsfw|sex|sexual|sexy|erotic|porn|explicit|lingerie|undress|"
    r"breasts?|nipples?|genitals?|penis|vagina|bikini|seductive|aroused|orgasm|fetish|bdsm)\b",
    re.I,
)


def check_prompt(prompt: str):
    """Return a refusal reason, or None if allowed."""
    ages = [int(a) for a in _AGE.findall(prompt)]
    minor = bool(_MINOR.search(prompt)) or any(a < 18 for a in ages)
    if minor and _SEXUAL.search(prompt):
        return "I won't generate nude or sexual images involving minors."
    return None


_EXOTIC_ART = re.compile(
    r"\b(nude|nudity|naked|topless|bottomless|nsfw|18\+|exotic|boudoir|sensual|seductive|lingerie|bikini|undress|figure\s+study|artistic\s+nude|erotic|sexy)\b",
    re.I,
)


# ---------------------------------------------------------------- generation
def model_present() -> bool:
    return (MODEL_DIR / "model_index.json").exists() and (MODEL_DIR / "unet").exists()


def generate(prompt: str, steps: int = 4, size: int = 512, seed=None) -> dict:
    reason = check_prompt(prompt)
    if reason:
        return {"ok": False, "error": reason}
    if not model_present():
        return {"ok": False, "error": "Image model isn't downloaded yet."}

    is_mature = bool(_SEXUAL.search(prompt) or _EXOTIC_ART.search(prompt))
    actual_steps = max(steps, 6) if is_mature else steps

    with _lock:
        import torch
        from diffusers import LatentConsistencyModelPipeline

        t0 = time.time()
        torch.set_num_threads(4)
        pipe = LatentConsistencyModelPipeline.from_pretrained(
            str(MODEL_DIR),
            torch_dtype=torch.float32,
            safety_checker=None,
            requires_safety_checker=False,
        )
        pipe.to("cpu")
        pipe.enable_attention_slicing()
        load_s = time.time() - t0

        full_prompt = prompt
        if is_mature:
            # Built-in 18+ / exotic art enhancer: anchor adult proportions, skin detail & lighting
            full_prompt = (
                f"adult, mature, {prompt}, detailed realistic skin texture, "
                "natural proportions, dramatic lighting, sharp focus, masterpiece"
            )

        gen = torch.Generator("cpu").manual_seed(seed if seed is not None else int(time.time()) % 2**31)
        t1 = time.time()
        with torch.inference_mode():
            image = pipe(
                prompt=full_prompt,
                num_inference_steps=actual_steps,
                guidance_scale=8.0,
                width=size,
                height=size,
                generator=gen,
                output_type="pil",
            ).images[0]
        gen_s = time.time() - t1

        del pipe
        gc.collect()

    name = f"img_{uuid.uuid4().hex[:10]}.png"
    image.save(IMAGE_DIR / name)
    return {"ok": True, "url": f"/images/{name}", "load_s": round(load_s, 1),
            "gen_s": round(gen_s, 1), "total_s": round(time.time() - t0, 1)}
