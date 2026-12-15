"""
Multi-model orchestrator for ORION AI.

Routes each request to the strongest available local LLM and local image engine
so all installed models work together as one cohesive unit.
"""
import re
from pathlib import Path

# Preferred specialists (matched against installed Ollama model names)
FLAGSHIP_MODELS = ("my-ai:latest", "hf.co/mradermacher/Qwen3.5-9B-heretic-v2-GGUF:Q3_K_M")
FAST_CODER_MODELS = (
    "qwen2.5-coder:7b",
    "qwen2.5:7b",
    "my-ai:latest",
)
HEAVY_MODELS = (
    "qwen2.5-coder:7b",
    "huihui_ai/qwen3-abliterated:14b",
    "qwen3:14b",
    "qwen2.5:14b",
    "huihui_ai/qwen3-abliterated:8b",
    "my-ai:latest",
)
AGENT_MODELS = FAST_CODER_MODELS + FLAGSHIP_MODELS
CODE_MODELS = FAST_CODER_MODELS
REASONING_MODELS = (
    "huihui_ai/qwen3-abliterated:14b",
    "qwen3:14b",
    "qwen2.5:14b",
    "my-ai:latest",
)
FAST_VOICE_MODELS = ("huihui_ai/llama3.2-abliterate:3b", "my-ai:latest")
VISION_MODELS = ("my-ai:latest", "huihui_ai/qwen2.5-vl-abliterated:3b")
FAST_VISION_MODELS = ("huihui_ai/qwen2.5-vl-abliterated:3b", "my-ai:latest")

_CODE_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".htm", ".css", ".scss",
    ".sql", ".sh", ".bash", ".bat", ".cmd", ".ps1", ".c", ".cpp", ".cc",
    ".h", ".hpp", ".cs", ".java", ".go", ".rs", ".rb", ".php", ".json", ".yaml", ".yml",
}

_CODE_RE = re.compile(
    r"\b(python|javascript|typescript|powershell|bash|sql|html|css|regex|refactor|debug|traceback|"
    r"stack\s*trace|syntax\s*error|function|class\s+\w+|api\s+endpoint|compile|algorithm|code\s+review|"
    r"write\s+(?:a\s+)?(?:script|code|function|program|query)|fix\s+(?:this|my)\s+code)\b|```",
    re.I,
)
_HEAVY_CODE_RE = re.compile(
    r"\b(architect\w*|system\s+design|refactor|full\s+(?:app|application|backend|api|system)|"
    r"build\s+(?:a|an)\s+(?:complete|full)\s+|multi[\s-]*threaded|async\s+pipeline|race\s+condition|"
    r"memory\s+leak|optimize\s+(?:this|my)\s+(?:code|algorithm|query)|security\s+audit|code\s+review|"
    r"debug\s+this|complex\s+(?:bug|error|algorithm))\b",
    re.I,
)
_REASONING_RE = re.compile(
    r"\b(think\s+deeply|step[\s-]*by[\s-]*step|analyze\s+in\s+depth|deep\s+analysis|prove\s+that|"
    r"logical\s+fallacy|pros\s+and\s+cons|compare\s+and\s+contrast|strategy\s+for|trade[\s-]*offs|"
    r"complex\s+problem|solve\s+this\s+puzzle|riddle|math\s+proof|first\s+principles|"
    r"create\s+a\s+(?:detailed\s+)?plan|roadmap|business\s+plan|financial\s+plan|game\s+plan|"
    r"design\s+a\s+system|evaluate\s+all|use\s+(?:the\s+)?14b|heavy\s+(?:model|brain|specialist))\b",
    re.I,
)
_LIVE_WEB_RE = re.compile(
    r"\b(today|tonight|right\s+now|currently|latest|recent|news|weather|price|stock|score|"
    r"released|2025|2026|who\s+is\s+the\s+current|search\s+(?:the\s+)?web|look\s+up|find\s+online)\b",
    re.I,
)
_LOCAL_FILES_RE = re.compile(
    r"\b(your\s+(?:own\s+)?(?:code|program\w*|files?|source|folder|ui|interface|settings)|"
    r"main\.py|image_gen\.py|router\.py|web_tools\.py|local_tools\.py|index\.html|"
    r"on\s+my\s+(?:desktop|computer|pc|documents|downloads|drive)|"
    r"in\s+my\s+(?:desktop|documents|downloads|folder)|list\s+(?:the\s+)?files|read\s+(?:the\s+)?file|"
    r"search\s+(?:my\s+)?files|what\s+files|edit\s+(?:your|the|this|a)\s+file|write\s+(?:a\s+)?file|"
    r"create\s+(?:a\s+)?(?:file|folder|script|project|app)|modify\s+(?:your|the|this)|update\s+(?:your|the|this)|"
    r"run\s+(?:a\s+)?(?:command|script|powershell|test)|execute\s+(?:a\s+)?(?:command|script|file)|"
    r"fix\s+(?:the|this|my|your)|install\s+\w+|check\s+(?:my|the)\s+(?:files|folder|code|system|pc|computer|logs?)|"
    r"organize\s+(?:my|the)|clean\s+up\s+(?:my|the)|inspect\s+(?:the|my|your))\b",
    re.I,
)
_STYLIZED_ART_RE = re.compile(
    r"\b(anime|manga|cartoon|comic\s+book|watercolor|oil\s+painting|acrylic\s+painting|"
    r"fantasy\s+art|digital\s+painting|concept\s+art|storybook|illustration|pixel\s+art|"
    r"cel[\s-]*shaded|studio\s+ghibli|chibi|ukiyo-e|stained\s+glass|sketch|charcoal\s+drawing)\b",
    re.I,
)


def _first_available(candidates: tuple[str, ...], installed: list[str]) -> str | None:
    inst_set = set(installed)
    for c in candidates:
        if c in inst_set:
            return c
    return installed[0] if installed else None


def pick_llm(
    user_text: str,
    mode: str,
    selected_model: str,
    installed_models: list[str],
    has_images: bool = False,
    attached_files: list[dict] | None = None,
    web_enabled: bool = True,
) -> tuple[str, str, bool]:
    """
    Choose the best local Ollama model for this turn.
    Returns (model_name, route_tag, enable_thinking).
    """
    if selected_model and selected_model != "auto":
        return selected_model, "manual", False

    files = attached_files or []
    has_code_file = any(Path(f.get("filename", "")).suffix.lower() in _CODE_EXTS for f in files)
    needs_web = web_enabled and bool(_LIVE_WEB_RE.search(user_text))

    # 1. Vision turns (photos attached or photo follow-ups)
    if has_images:
        m = _first_available(VISION_MODELS, installed_models) or "my-ai:latest"
        return m, "auto:vision", False

    # 2. Local file / system / self-code agentic tasks -> Devstral 24B agent specialist (fallback: flagship)
    if _LOCAL_FILES_RE.search(user_text):
        m = _first_available(AGENT_MODELS, installed_models) or "my-ai:latest"
        return m, "auto:agent", False

    # 3. Live web / current events -> flagship tool-calling brain
    if needs_web:
        m = _first_available(FLAGSHIP_MODELS, installed_models) or "my-ai:latest"
        return m, "auto:web", False

    # 4. Heavy coding / architecture / complex debugging -> 14B Heavy Specialist
    large_code_file = has_code_file and any((f.get("char_count") or 0) > 2500 for f in files)
    if large_code_file or (_CODE_RE.search(user_text) and _HEAVY_CODE_RE.search(user_text)):
        m = _first_available(HEAVY_MODELS, installed_models) or "my-ai:latest"
        return m, "auto:heavy-code", False

    # 5. Deep reasoning / planning / strategy -> 14B Heavy Specialist
    if _REASONING_RE.search(user_text):
        m = _first_available(HEAVY_MODELS, installed_models) or "my-ai:latest"
        return m, "auto:heavy-reasoning", False

    # 6. Quick/standard coding -> fast Qwen2.5 7B specialist
    if has_code_file or _CODE_RE.search(user_text):
        m = _first_available(CODE_MODELS, installed_models) or "my-ai:latest"
        return m, "auto:code", False

    # 7. Live Voice HUD short conversational turns -> ultra-fast 3B model
    if mode == "voice" and not files and len(user_text.split()) <= 24:
        m = _first_available(FAST_VOICE_MODELS, installed_models) or "my-ai:latest"
        return m, "auto:voice", False

    # 8. Default flagship generalist
    m = _first_available(FLAGSHIP_MODELS, installed_models) or "my-ai:latest"
    return m, "auto:general", False


def pick_vision_reviewer(installed_models: list[str]) -> str | None:
    """Pick the fastest available vision model for post-render image review."""
    return _first_available(FAST_VISION_MODELS, installed_models)


def pick_image_engine(prompt: str, available: dict[str, bool], preference: str = "auto") -> str:
    """
    Choose the best local image engine for a prompt:
    - Photorealism, poses, portraits, scenes -> RealVisXL V5.0 Lightning (Vulkan GPU)
    - Explicit stylized / anime / painterly / fantasy art -> LCM DreamShaper v7 (if installed)
    """
    if preference != "auto" and available.get(preference):
        return preference

    if _STYLIZED_ART_RE.search(prompt) and available.get("dreamshaper_cpu"):
        return "dreamshaper_cpu"
    if available.get("vulkan_sdxl"):
        return "vulkan_sdxl"
    if available.get("rv6_cpu"):
        return "rv6_cpu"
    if available.get("dreamshaper_cpu"):
        return "dreamshaper_cpu"
    return "vulkan_sdxl"
