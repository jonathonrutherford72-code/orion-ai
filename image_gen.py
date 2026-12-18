"""
Local image generation for ORION AI.

Engine priority:
1. RealVisXL V5.0 Lightning (SDXL) on AMD Vulkan GPU via stable-diffusion.cpp (sd-cli.exe)
   - 896x896 photorealistic output in 6 steps, dual text encoders, far stronger pose & anatomy understanding.
2. Realistic Vision V6.0 + LCM-LoRA (SD 1.5, CPU fallback).
3. LCM DreamShaper v7 (SD 1.5, CPU fallback).

Safety rules:


"""
import gc
import os
import re
import subprocess
import sys
import tempfile

_SUBPROC_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
import threading
import time
import uuid
from pathlib import Path
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).parent
IMAGE_DIR = BASE_DIR / "data" / "images"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

SD_VULKAN_EXE = BASE_DIR / "bin" / "sd-vulkan" / "sd-cli.exe"
REALVISXL_FILE = BASE_DIR / "models" / "realvisxl_v5_lightning" / "RealVisXL_V5.0_Lightning_fp16.safetensors"
OPENPOSE_SDXL_FILE = BASE_DIR / "models" / "controlnet" / "openpose_sdxl" / "diffusion_pytorch_model.safetensors"
ESRGAN_FILE = BASE_DIR / "models" / "upscalers" / "RealESRGAN_x4plus.pth"

RV_MODEL_DIR = BASE_DIR / "models" / "realistic_vision_v6"
LCM_LORA_DIR = BASE_DIR / "models" / "lcm_lora_sd15"

_FALLBACK_CANDIDATES = [
    BASE_DIR / "models" / "lcm_dreamshaper_v7",
    BASE_DIR.parent / "jarvis" / "jarvis" / "models" / "lcm_dreamshaper_v7",
]


def _has_vulkan_sdxl() -> bool:
    return SD_VULKAN_EXE.exists() and REALVISXL_FILE.exists()


def has_openpose() -> bool:
    import pose_extract
    return _has_vulkan_sdxl() and OPENPOSE_SDXL_FILE.exists() and pose_extract.available()


def has_upscaler() -> bool:
    return SD_VULKAN_EXE.exists() and ESRGAN_FILE.exists()


def _has_rv_model() -> bool:
    return (
        (RV_MODEL_DIR / "model_index.json").exists()
        and (
            (RV_MODEL_DIR / "unet" / "diffusion_pytorch_model.bin").exists()
            or (RV_MODEL_DIR / "unet" / "diffusion_pytorch_model.safetensors").exists()
            or (RV_MODEL_DIR / "unet" / "diffusion_pytorch_model.fp16.safetensors").exists()
        )
        and (LCM_LORA_DIR / "pytorch_lora_weights.safetensors").exists()
    )


def resolve_fallback_dir() -> Path:
    for cand in _FALLBACK_CANDIDATES:
        if (cand / "model_index.json").exists() and (cand / "unet").exists():
            return cand
    return _FALLBACK_CANDIDATES[0]


def available_engines() -> dict[str, bool]:
    d = resolve_fallback_dir()
    return {
        "vulkan_sdxl": _has_vulkan_sdxl(),
        "rv6_cpu": _has_rv_model(),
        "dreamshaper_cpu": (d / "model_index.json").exists() and (d / "unet").exists(),
    }


def model_present() -> bool:
    return any(available_engines().values())


def active_model_label(engine: str = "auto") -> str:
    avail = available_engines()
    if engine == "vulkan_sdxl" or (engine == "auto" and avail["vulkan_sdxl"]):
        return "RealVisXL V5.0 Lightning (Vulkan GPU)"
    if engine == "rv6_cpu" or (engine == "auto" and avail["rv6_cpu"]):
        return "Realistic Vision V6.0 + LCM (CPU)"
    return "LCM DreamShaper v7 (CPU)"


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
    m = _TRIGGER.match(message)
    if not m:
        return None
    if not _SLASH_CMD.match(message) and _NEEDS_NOUN.search(m.group(0)) and not _IMAGE_NOUN.search(m.group(0)):
        return None
    prompt = message[m.end():].strip(" .!?")
    return prompt or None


# ---------------------------------------------------------------- safety checks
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
_UNDRESS = re.compile(
    r"\b(undress\w*|unclothe\w*|strip\w*|remove\s+(?:her|his|their|the)?\s*cloth\w*|without\s+cloth\w*|"
    r"no\s+cloth\w*|take\s+off|x-?ray|see[\s-]?through)\b",
    re.I,
)
_EXOTIC_ART = re.compile(
    r"\b(nude|nudity|naked|topless|bottomless|nsfw|18\+|exotic|boudoir|sensual|seductive|lingerie|bikini|undress|figure\s+study|artistic\s+nude|erotic|sexy)\b",
    re.I,
)

_NON_PHOTO_STYLE = re.compile(
    r"\b(anime|manga|cartoon|comic|watercolor|oil\s+painting|acrylic|sketch|pencil\s+drawing|"
    r"charcoal|pixel\s+art|3d\s+render|cgi|claymation|low\s+poly|vector|flat\s+design|line\s+art|"
    r"impressionist|cubist|surrealist\s+painting|stained\s+glass|woodcut|ukiyo-e)\b",
    re.I,
)

_PHOTO_NEG = (
    "bad anatomy, bad hands, extra fingers, fused fingers, deformed eyes, cross-eyed, "
    "blurry, low quality, cgi, 3d render, illustration, cartoon, anime, plastic skin, "
    "airbrushed, oversaturated, watermark, text, logo"
)
_ART_NEG = (
    "bad anatomy, bad hands, extra fingers, fused fingers, deformed eyes, blurry, "
    "low quality, watermark, text, logo"
)
_PORTRAIT_RE = re.compile(
    r"\b(portrait|full[\s-]*body|standing|woman|man|girl|guy|person|maiden|warrior|knight|valkyrie|"
    r"headshot|close[\s-]*up|upper[\s-]*body|waist[\s-]*deep|sitting|kneeling|model|figure|character)\b",
    re.I,
)
_LANDSCAPE_RE = re.compile(
    r"\b(landscape|panoram\w*|wide[\s-]*angle|wide[\s-]*shot|horizon|mountain\s+range|cityscape|skyline|scenery)\b",
    re.I,
)


_YOGA_POSE_FP = re.compile(r"\b(happy\s+baby(?:\s+pose)?|child'?s\s+pose)\b", re.I)


def check_prompt(prompt: str):
    """Return a refusal reason, or None if allowed."""
    # Strip literal yoga pose names ("happy baby pose", "child's pose") so they don't false-positive on "baby"/"child"
    scrubbed = _YOGA_POSE_FP.sub("yoga pose", prompt)
    ages = [int(a) for a in _AGE.findall(scrubbed)]
    minor = bool(_MINOR.search(scrubbed)) or any(a < 18 for a in ages)
    if minor and _SEXUAL.search(prompt):
        return "I won't generate nude or sexual images involving minors."
    return None


def check_ref_prompt(prompt: str):
    """Reference photos may show real people: never sexualize or undress them."""
    if _SEXUAL.search(prompt) or _UNDRESS.search(prompt) or _EXOTIC_ART.search(prompt):
        return "I won't create nude or sexualized versions of a real photo. Try a style or scene change instead."
    return None


def _enhance_prompt(prompt: str, use_ref: bool) -> tuple[str, str]:
    is_art = bool(_NON_PHOTO_STYLE.search(prompt))
    if is_art:
        return prompt, _ART_NEG
    is_mature = bool(not use_ref and (_SEXUAL.search(prompt) or _EXOTIC_ART.search(prompt)))
    prefix = "" if re.match(r"^\s*(raw\s+photo|candid\s+photo|photograph)\b", prompt, re.I) else "RAW photo, "
    if is_mature:
        full = f"{prefix}adult, mature, {prompt}, natural skin texture, sharp focus, 85mm lens"
    else:
        full = f"{prefix}{prompt}, natural skin texture, sharp focus, 85mm lens"
    return full, _PHOTO_NEG


def _choose_sdxl_size(prompt: str, default_size: int = 960) -> tuple[int, int]:
    """Pick SDXL-native aspect ratio so faces and hands get maximum pixel resolution."""
    if _LANDSCAPE_RE.search(prompt) and not _PORTRAIT_RE.search(prompt):
        return 1152, 832
    if _PORTRAIT_RE.search(prompt):
        return 832, 1152
    return default_size, default_size


def _prepare_ref_image(ref_image_path: str, max_side: int = 896, align: int = 64) -> Image.Image:
    """Load and resize a reference photo to dimensions divisible by `align` (preserving aspect ratio)."""
    img = ImageOps.exif_transpose(Image.open(ref_image_path)).convert("RGB")
    w, h = img.size
    scale = max_side / max(w, h)
    nw = max(align, int(round(w * scale / align)) * align)
    nh = max(align, int(round(h * scale / align)) * align)
    return img.resize((nw, nh), Image.Resampling.LANCZOS)


_STEP_RE = re.compile(r"\|\s*(\d+)\s*/\s*(\d+)")


def _generate_vulkan_sdxl(full_prompt: str, neg_prompt: str, seed: int,
                          ref_image_path: str = None, strength: float = 0.6,
                          pose_image_path: str = None, control_strength: float = 0.85,
                          size: int = 960, steps: int = 6,
                          progress_cb=None) -> dict:
    t0 = time.time()
    out_name = f"img_{uuid.uuid4().hex[:10]}.png"
    out_path = IMAGE_DIR / out_name
    tmp_ref = None
    tmp_pose = None
    actual_steps = max(5, min(steps, 10))
    use_pose = bool(pose_image_path and has_openpose())

    def report(label: str, pct: int | None):
        if progress_cb:
            try:
                progress_cb(label, pct)
            except Exception:
                pass

    try:
        width, height = _choose_sdxl_size(full_prompt, default_size=size)
        if use_pose:
            import pose_extract
            report("Extracting OpenPose stick-figure skeleton…", 6)
            fd_p, tmp_p = tempfile.mkstemp(suffix=".png")
            os.close(fd_p)
            tmp_pose = Path(tmp_p)
            _, n_people, (pw, ph) = pose_extract.extract_openpose_skeleton(
                pose_image_path, str(tmp_pose), max_side=min(size, 768), align=64
            )
            if n_people == 0:
                return {"ok": False, "error": "No human pose was detected in the reference image for OpenPose."}
            width, height = pw, ph
            report(f"Detected {n_people} pose skeleton(s); loading ControlNet OpenPose on RX 580…", 10)
        else:
            report("Loading RealVisXL V5.0 Lightning onto RX 580 Vulkan GPU…", 8)

        backend_spec = (
            "clip=cpu,vae=vulkan0,diffusion=vulkan0,controlnet=cpu"
            if use_pose else "clip=cpu,vae=vulkan0,diffusion=vulkan0"
        )
        cmd = [
            str(SD_VULKAN_EXE),
            "-m", str(REALVISXL_FILE),
            "-p", full_prompt,
            "-n", neg_prompt,
            "--steps", str(actual_steps),
            "--cfg-scale", "1.8",
            "--sampling-method", "dpm++2m",
            "--scheduler", "sgm_uniform",
            "--backend", backend_spec,
            "--max-vram", "-1.5",
            "--batched-cfg", "off",
            "--offload-to-cpu",
            "--force-sdxl-vae-conv-scale",
            "--vae-tiling",
            "--vae-tile-size", "384x384",
            "-s", str(seed),
            "-o", str(out_path),
        ]
        if use_pose:
            cmd.extend([
                "--control-net", str(OPENPOSE_SDXL_FILE),
                "--control-image", str(tmp_pose),
                "--control-strength", f"{control_strength:.2f}",
            ])
        elif ref_image_path:
            edit_side = min(size, 768)
            init_img = _prepare_ref_image(ref_image_path, max_side=edit_side, align=64)
            width, height = init_img.size
            fd, tmp_path = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            tmp_ref = Path(tmp_path)
            init_img.save(tmp_ref, format="PNG")
            cmd.extend(["-i", str(tmp_ref), "--strength", f"{strength:.2f}"])

        cmd.extend(["-W", str(width), "-H", str(height)])

        proc = subprocess.Popen(
            cmd,
            cwd=str(SD_VULKAN_EXE.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            creationflags=_SUBPROC_FLAGS,
        )
        tail_chunks = []
        buf = b""
        last_step = 0
        max_pct = 8
        seen_diffusion = False

        def emit(label: str, pct: int):
            nonlocal max_pct
            pct = max(max_pct, min(98, pct))
            max_pct = pct
            report(label, pct)

        while True:
            ch = proc.stdout.read(64)
            if not ch:
                break
            buf += ch
            if b"\r" in buf or b"\n" in buf:
                parts = re.split(rb"[\r\n]+", buf)
                buf = parts.pop()
                for raw_line in parts:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    tail_chunks.append(line)
                    if len(tail_chunks) > 40:
                        tail_chunks.pop(0)
                    low = line.lower()
                    if "conditioning" in low and not seen_diffusion:
                        emit("Encoding prompt with SDXL text encoders…", 18)
                    elif ("decoding" in low or "decode_first_stage" in low) and seen_diffusion:
                        emit(f"Decoding {width}×{height} image (VAE)…", 92)
                    m = _STEP_RE.search(line)
                    if m:
                        cur, tot = int(m.group(1)), max(1, int(m.group(2)))
                        if 2 <= tot <= actual_steps + 1:
                            seen_diffusion = True
                            if cur != last_step:
                                last_step = cur
                                pct = 24 + int(66 * (cur / tot))
                                mode_tag = "Editing photo" if ref_image_path else "Rendering"
                                emit(f"{mode_tag} step {cur}/{tot} on RX 580 Vulkan ({width}×{height})…", pct)
                        elif not seen_diffusion and tot > 10:
                            pct = 10 + int(12 * (cur / tot))
                            emit("Preparing model & image tensors…", pct)
                        elif seen_diffusion and tot > 10:
                            pct = 90 + int(7 * (cur / tot))
                            emit(f"Decoding {width}×{height} image…", pct)

        proc.wait(timeout=300)
        if proc.returncode != 0 or not out_path.exists():
            err_tail = "\n".join(tail_chunks[-12:])[-400:]
            vram_oom = (
                proc.returncode in (3221226505, -1073740791)
                or "OutOfDeviceMemory" in err_tail
                or "Failed to allocate pinned memory" in err_tail
            )
            if vram_oom:
                # Automatic low-VRAM retry: cap Vulkan at 4 GiB and run VAE on CPU
                report("VRAM tight — retrying in low-VRAM safe mode…", 12)
                retry_cmd = list(cmd)
                for idx, tok in enumerate(retry_cmd):
                    if tok == "--max-vram" and idx + 1 < len(retry_cmd):
                        retry_cmd[idx + 1] = "4.0"
                    elif tok == "--backend" and idx + 1 < len(retry_cmd):
                        retry_cmd[idx + 1] = retry_cmd[idx + 1].replace("vae=vulkan0", "vae=cpu")
                rproc = subprocess.run(
                    retry_cmd,
                    cwd=str(SD_VULKAN_EXE.parent),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    creationflags=_SUBPROC_FLAGS,
                    timeout=360,
                )
                if rproc.returncode != 0 or not out_path.exists():
                    r_tail = (rproc.stdout or b"").decode("utf-8", errors="replace")[-400:]
                    return {"ok": False, "error": f"Vulkan render failed (code {rproc.returncode}): {r_tail}"}
            else:
                return {"ok": False, "error": f"Vulkan render failed (code {proc.returncode}): {err_tail}"}

        report("Finalizing image…", 98)
        total_s = time.time() - t0
        return {
            "ok": True,
            "url": f"/images/{out_name}",
            "load_s": 0.0,
            "gen_s": round(total_s, 1),
            "total_s": round(total_s, 1),
            "used_ref": bool(ref_image_path and not use_pose),
            "used_pose": use_pose,
            "engine": "RealVisXL V5.0 + OpenPose (Vulkan GPU)" if use_pose else "RealVisXL V5.0 Lightning (Vulkan GPU)",
        }
    finally:
        for p_tmp in (tmp_ref, tmp_pose):
            if p_tmp and p_tmp.exists():
                try:
                    p_tmp.unlink()
                except Exception:
                    pass


def upscale_image(image_path: str, scale: int = 2, progress_cb=None) -> dict:
    """Upscale an image using Real-ESRGAN on RX 580 Vulkan GPU via sd-cli.exe -M upscale."""
    if not has_upscaler():
        return {"ok": False, "error": "Real-ESRGAN upscaler isn't installed yet."}
    src = Path(image_path)
    if not src.exists():
        return {"ok": False, "error": "Source image not found."}

    def report(label: str, pct: int | None):
        if progress_cb:
            try:
                progress_cb(label, pct)
            except Exception:
                pass

    t0 = time.time()
    out_name = f"hd_{uuid.uuid4().hex[:10]}.png"
    out_path = IMAGE_DIR / out_name
    fd_raw, tmp_raw = tempfile.mkstemp(suffix=".png")
    os.close(fd_raw)
    tmp_raw_path = Path(tmp_raw)

    with _lock:
        try:
            with Image.open(src) as im:
                orig_w, orig_h = im.size
            report(f"Upscaling {orig_w}×{orig_h} with Real-ESRGAN on RX 580 Vulkan…", 12)
            cmd = [
                str(SD_VULKAN_EXE),
                "-M", "upscale",
                "--upscale-model", str(ESRGAN_FILE),
                "--upscale-tile-size", "128",
                "-i", str(src),
                "-o", str(tmp_raw_path),
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=str(SD_VULKAN_EXE.parent),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
                creationflags=_SUBPROC_FLAGS,
            )
            tail = []
            buf = b""
            max_pct = 12
            while True:
                ch = proc.stdout.read(64)
                if not ch:
                    break
                buf += ch
                if b"\r" in buf or b"\n" in buf:
                    parts = re.split(rb"[\r\n]+", buf)
                    buf = parts.pop()
                    for raw_line in parts:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        tail.append(line)
                        if len(tail) > 30:
                            tail.pop(0)
                        m = _STEP_RE.search(line)
                        if m:
                            cur, tot = int(m.group(1)), max(1, int(m.group(2)))
                            pct = max(max_pct, min(92, 15 + int(75 * (cur / tot))))
                            max_pct = pct
                            report(f"Real-ESRGAN tile {cur}/{tot} on RX 580 Vulkan…", pct)

            proc.wait(timeout=300)
            if proc.returncode != 0 or not tmp_raw_path.exists():
                return {"ok": False, "error": f"Upscale failed (code {proc.returncode}): " + "\n".join(tail[-8:])[-300:]}

            report("Saving HD image…", 95)
            with Image.open(tmp_raw_path) as up_im:
                if scale == 2:
                    # Clean 2x supersampling from 4x ESRGAN output for crisp HD without giant 3584px files
                    target_w, target_h = orig_w * 2, orig_h * 2
                    final_im = up_im.resize((target_w, target_h), Image.Resampling.LANCZOS)
                    final_im.save(out_path, format="PNG")
                    fw, fh = target_w, target_h
                else:
                    up_im.save(out_path, format="PNG")
                    fw, fh = up_im.size

            total_s = time.time() - t0
            return {
                "ok": True,
                "url": f"/images/{out_name}",
                "width": fw,
                "height": fh,
                "gen_s": round(total_s, 1),
                "engine": f"Real-ESRGAN {scale}× HD (Vulkan GPU)",
            }
        finally:
            if tmp_raw_path.exists():
                try:
                    tmp_raw_path.unlink()
                except Exception:
                    pass


def generate(prompt: str, steps: int = 6, size: int = 960, seed=None,
             ref_image_path: str = None, strength: float = 0.6,
             pose_image_path: str = None, control_strength: float = 0.85,
             engine: str = "auto", progress_cb=None) -> dict:
    reason = check_prompt(prompt)
    if reason:
        return {"ok": False, "error": reason}
    use_pose = bool(pose_image_path and Path(pose_image_path).exists() and has_openpose())
    use_ref = bool(not use_pose and ref_image_path and Path(ref_image_path).exists())
    if use_ref:
        ref_reason = check_ref_prompt(prompt)
        if ref_reason:
            return {"ok": False, "error": ref_reason}
    avail = available_engines()
    if not any(avail.values()):
        return {"ok": False, "error": "Image model isn't downloaded yet. Run download_models.py."}

    import router
    chosen = "vulkan_sdxl" if use_pose else router.pick_image_engine(prompt, avail, preference=engine)
    full_prompt, neg_prompt = _enhance_prompt(prompt, use_ref)
    actual_seed = seed if seed is not None else int(time.time()) % 2**31

    with _lock:
        if chosen == "vulkan_sdxl" and avail["vulkan_sdxl"]:
            return _generate_vulkan_sdxl(
                full_prompt=full_prompt,
                neg_prompt=neg_prompt,
                seed=actual_seed,
                ref_image_path=ref_image_path if use_ref else None,
                strength=strength,
                pose_image_path=pose_image_path if use_pose else None,
                control_strength=control_strength,
                size=size,
                steps=steps,
                progress_cb=progress_cb,
            )

        # CPU diffusers engine (Realistic Vision V6.0 + LCM or DreamShaper v7)
        import torch
        from diffusers import (
            LCMScheduler,
            LatentConsistencyModelImg2ImgPipeline,
            LatentConsistencyModelPipeline,
            StableDiffusionImg2ImgPipeline,
            StableDiffusionPipeline,
        )

        use_rv = (chosen == "rv6_cpu" and avail["rv6_cpu"])
        cpu_size = min(size, 512)
        actual_steps = 8 if use_rv else 6
        eng_name = active_model_label(chosen)
        if progress_cb:
            progress_cb(f"Loading {eng_name}…", 10)

        t0 = time.time()
        torch.set_num_threads(min(8, os.cpu_count() or 4))

        if use_rv:
            has_fp16 = (RV_MODEL_DIR / "unet" / "diffusion_pytorch_model.fp16.safetensors").exists()
            pipe_cls = StableDiffusionImg2ImgPipeline if use_ref else StableDiffusionPipeline
            load_kw = {"dtype": torch.float32, "safety_checker": None, "requires_safety_checker": False}
            if has_fp16:
                load_kw["variant"] = "fp16"
            pipe = pipe_cls.from_pretrained(str(RV_MODEL_DIR), **load_kw)
            pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
            pipe.load_lora_weights(str(LCM_LORA_DIR))
            pipe.fuse_lora()
        else:
            model_dir = resolve_fallback_dir()
            pipe_cls = LatentConsistencyModelImg2ImgPipeline if use_ref else LatentConsistencyModelPipeline
            pipe = pipe_cls.from_pretrained(
                str(model_dir),
                dtype=torch.float32,
                safety_checker=None,
                requires_safety_checker=False,
            )

        pipe.to("cpu")
        pipe.enable_attention_slicing()
        load_s = time.time() - t0

        def _step_cb(_pipe, step_idx, _t, kw):
            if progress_cb:
                cur = step_idx + 1
                pct = 18 + int(76 * (cur / max(1, actual_steps)))
                progress_cb(f"Rendering step {cur}/{actual_steps} on CPU ({eng_name})…", pct)
            return kw

        gen = torch.Generator("cpu").manual_seed(actual_seed)
        t1 = time.time()
        with torch.inference_mode():
            if use_ref:
                init_img = _prepare_ref_image(ref_image_path, max_side=cpu_size, align=8)
                call_kw = {
                    "prompt": full_prompt,
                    "image": init_img,
                    "strength": strength,
                    "num_inference_steps": actual_steps,
                    "guidance_scale": 1.8,
                    "generator": gen,
                    "output_type": "pil",
                    "callback_on_step_end": _step_cb,
                }
                if use_rv:
                    call_kw["negative_prompt"] = neg_prompt
                image = pipe(**call_kw).images[0]
            else:
                call_kw = {
                    "prompt": full_prompt,
                    "num_inference_steps": actual_steps,
                    "guidance_scale": 1.8,
                    "width": cpu_size,
                    "height": cpu_size,
                    "generator": gen,
                    "output_type": "pil",
                    "callback_on_step_end": _step_cb,
                }
                if use_rv:
                    call_kw["negative_prompt"] = neg_prompt
                image = pipe(**call_kw).images[0]
        gen_s = time.time() - t1

        del pipe
        gc.collect()

    name = f"img_{uuid.uuid4().hex[:10]}.png"
    image.save(IMAGE_DIR / name)
    return {
        "ok": True,
        "url": f"/images/{name}",
        "load_s": round(load_s, 1),
        "gen_s": round(gen_s, 1),
        "total_s": round(time.time() - t0, 1),
        "used_ref": use_ref,
        "engine": active_model_label(chosen),
    }
