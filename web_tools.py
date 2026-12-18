"""
Autonomous live web search (DuckDuckGo via ddgs) and webpage reader (lxml)
ported from all-uncensored-ai's web_chat.py for ORION AI.
"""
import re
import urllib.request

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None

try:
    from lxml import html as lxml_html
except ImportError:
    lxml_html = None

MAX_PAGE_CHARS = 5000


def web_available() -> bool:
    return DDGS is not None


def tool_web_search(query: str, max_results: int = 5) -> str:
    if DDGS is None:
        return "Web search unavailable: ddgs package is not installed."
    q = (query or "").strip()
    if not q:
        return "Empty search query."
    try:
        results = list(DDGS(timeout=10).text(q, max_results=max_results))
    except Exception as exc:
        return f"Web search failed (possibly offline): {exc}"
    if not results:
        return "No search results found."
    lines = []
    for i, r in enumerate(results, 1):
        title = (r.get("title") or "").strip()
        href = (r.get("href") or r.get("link") or "").strip()
        body = (r.get("body") or r.get("snippet") or "").strip()
        lines.append(f"[{i}] {title}\nURL: {href}\n{body}")
    return "\n\n".join(lines)


def tool_fetch_webpage(url: str) -> str:
    if not isinstance(url, str):
        return "Invalid URL. Must start with http:// or https://."
    url = re.split(r"[\s<>\"']", url.strip())[0]
    if not url.startswith(("http://", "https://")):
        return "Invalid URL. Must start with http:// or https://."
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
            )
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read(250_000)
            text = raw.decode("utf-8", errors="replace")
    except Exception as exc:
        return f"Could not fetch webpage: {exc}"

    if lxml_html is not None:
        try:
            doc = lxml_html.fromstring(text)
            for tag in doc.xpath("//script|//style|//noscript|//svg|//nav|//footer"):
                tag.drop_tree()
            cleaned = doc.text_content()
        except Exception:
            cleaned = re.sub(r"<[^>]+>", " ", text)
    else:
        cleaned = re.sub(r"<[^>]+>", " ", text)

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > MAX_PAGE_CHARS:
        cleaned = cleaned[:MAX_PAGE_CHARS] + "... [truncated]"
    return cleaned or "Page had no readable text."


def build_tool_schemas(web_enabled: bool, image_enabled: bool, has_attached_photo: bool) -> list[dict]:
    tools = []
    if web_enabled and DDGS is not None:
        tools.extend([
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": (
                        "Search the live web using DuckDuckGo. Write a concise, focused search "
                        "query (not the user's whole message). Use this whenever you need current "
                        "events, recent news, live data, prices, weather, software versions, or "
                        "facts you are unsure about."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Concise search query to run on DuckDuckGo.",
                            }
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_webpage",
                    "description": (
                        "Download and read the main text of a webpage URL from search results "
                        "when you need more detail than the search snippet provides."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "Full http:// or https:// URL to read.",
                            }
                        },
                        "required": ["url"],
                    },
                },
            },
        ])

    if image_enabled:
        ref_desc = (
            "Set true ONLY if the user wants to restyle or transform the photo they just attached."
            if has_attached_photo
            else "Always false when no photo is attached."
        )
        tools.append({
            "type": "function",
            "function": {
                "name": "generate_image",
                "description": (
                    "Generate a new image locally using Stable Diffusion. Call this ONLY when the user "
                    "explicitly asks to create, draw, paint, render, show, or restyle a picture. "
                    "Do NOT call this for normal questions or when asked to describe an attached photo."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": (
                                "Vivid, concise Stable Diffusion prompt describing subject, natural lighting, "
                                "camera angle/lens, setting, and realistic textures (unless the user asked for "
                                "a specific art style like anime or painting). If restyling an attached photo, "
                                "describe only the requested style or changes."
                            ),
                        },
                        "use_attached_photo": {
                            "type": "boolean",
                            "description": ref_desc,
                        },
                        "strength": {
                            "type": "number",
                            "description": (
                                "Optional img2img denoise strength (0.25 to 0.85, default 0.58) when editing an attached photo: "
                                "use 0.35-0.45 for subtle lighting/color/detail tweaks, 0.55-0.62 for background/scene changes, "
                                "and 0.70-0.80 for full style transfers."
                            ),
                        },
                    },
                    "required": ["prompt"],
                },
            },
        })
        tools.append({
            "type": "function",
            "function": {
                "name": "upscale_image",
                "description": (
                    "Pure super-resolution upscaling (2x or 4x HD) using local Real-ESRGAN on GPU. "
                    "Call this whenever the user asks to improve, better, or increase the resolution, "
                    "sharpen, deblur, or make an attached or recent image HD/4K without altering its content."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "scale": {
                            "type": "integer",
                            "enum": [2, 4],
                            "description": "Upscale factor: 2 for crisp 2x HD (default), or 4 for 4x ultra-HD.",
                        },
                    },
                    "required": [],
                },
            },
        })
    return tools
