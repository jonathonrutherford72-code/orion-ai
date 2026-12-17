"""
Lightweight ECC (Everything Claude Code) integration for YGGDRASIL AI.

Brings affaan-m/ECC's highest-value ideas to local 7B-9B LLMs without context bloat:
1. On-demand Skills (`skills/*.md` via `list_skills` & `load_skill`)
2. Continuous Learning / Instincts (`data/instincts.json` via `save_instinct` & `/learn`)
3. Focused Slash Command workflows (`/plan`, `/review`, `/debug`, `/security`, `/tdd`, `/research`, `/analyze`, `/skills`)
"""
import json
import re
import time
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent
SKILLS_DIR = BASE_DIR / "skills"
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
INSTINCTS_FILE = DATA_DIR / "instincts.json"
MAX_INSTINCTS = 40

SLASH_SKILL_MAP = {
    "/plan": ("planner", "Create a concrete, step-by-step implementation plan before making changes."),
    "/review": ("code-reviewer", "Perform a thorough code review highlighting bugs, edge cases, and fixes."),
    "/pyreview": ("python-reviewer", "Perform a Python-focused code review."),
    "/debug": ("silent-failure-hunter", "Hunt down root causes, silent failures, and swallowed errors."),
    "/security": ("security-reviewer", "Audit for security vulnerabilities, unsafe inputs, and exposed secrets."),
    "/tdd": ("tdd-guide", "Apply test-driven development: write/verify tests alongside the implementation."),
    "/research": ("deep-research", "Conduct thorough multi-source research and synthesize findings clearly."),
    "/analyze": ("conversation-analyzer", "Analyze the conversation subtext, patterns, and dynamics in depth."),
}


# ------------------------------------------------------------------ skills
def list_available_skills() -> list[dict]:
    if not SKILLS_DIR.exists():
        return []
    out = []
    for p in sorted(SKILLS_DIR.glob("*.md")):
        summary = ""
        try:
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines()[:6]:
                s = line.strip()
                if s.startswith(">"):
                    summary = s.lstrip("> ").strip()
                    break
        except Exception:
            pass
        out.append({"name": p.stem, "summary": summary})
    return out


def tool_list_skills() -> str:
    skills = list_available_skills()
    if not skills:
        return "No playbooks found in skills/."
    lines = [f"- {s['name']}: {s['summary'] or 'Playbook'}" for s in skills]
    return "Available YGGDRASIL / ECC playbooks (call load_skill(name) to load one):\n" + "\n".join(lines)


def tool_load_skill(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]", "", (name or "").strip().lower().removesuffix(".md"))
    if not clean:
        return "Provide a skill name. Use list_skills() to see available playbooks."
    p = SKILLS_DIR / f"{clean}.md"
    if not p.exists():
        # Partial match fallback
        matches = [f for f in SKILLS_DIR.glob("*.md") if clean in f.stem.lower()]
        if len(matches) == 1:
            p = matches[0]
        else:
            return f"Skill '{name}' not found. " + tool_list_skills()
    try:
        return p.read_text(encoding="utf-8", errors="ignore").strip()
    except Exception as e:
        return f"Failed to read skill '{clean}': {e}"


# ------------------------------------------------------------------ continuous learning (instincts)
def load_instincts() -> list[dict]:
    if INSTINCTS_FILE.exists():
        try:
            data = json.loads(INSTINCTS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [x for x in data if isinstance(x, dict) and str(x.get("lesson") or "").strip()]
        except Exception:
            pass
    return []


def _write_instincts(items: list[dict]) -> None:
    INSTINCTS_FILE.write_text(json.dumps(items[-MAX_INSTINCTS:], indent=2), encoding="utf-8")


def save_instinct(lesson: str, category: str = "general") -> tuple[bool, list[dict]]:
    clean = re.sub(r"\s+", " ", (lesson or "").strip())[:240]
    cat = re.sub(r"[^a-zA-Z0-9_-]", "", (category or "general").strip().lower()) or "general"
    if not clean:
        return False, load_instincts()
    items = load_instincts()
    low = clean.lower()
    for it in items:
        if str(it.get("lesson", "")).lower() == low:
            return False, items
    items.append({"lesson": clean, "category": cat, "created_at": round(time.time(), 1)})
    _write_instincts(items)
    return True, items[-MAX_INSTINCTS:]


def delete_instinct(idx: int) -> list[dict]:
    items = load_instincts()
    if 0 <= idx < len(items):
        items.pop(idx)
        _write_instincts(items)
    return items


def format_instincts_for_prompt(max_items: int = 15) -> str:
    items = load_instincts()
    if not items:
        return ""
    lines = [f"- [{it.get('category', 'general')}] {it['lesson']}" for it in items[-max_items:]]
    return "\nLearned instincts & preferences (apply automatically):\n" + "\n".join(lines)


# ------------------------------------------------------------------ slash commands
def resolve_slash_command(user_text: str) -> dict:
    """
    Detect ECC slash commands:
    - /skills -> returns immediate_reply listing playbooks & commands
    - /learn <lesson> -> saves instinct immediately and returns immediate_reply
    - /plan, /review, /debug, /security, /tdd, /research, /analyze -> returns skill_prompt to inject
    """
    t = (user_text or "").strip()
    low = t.lower()
    if low == "/skills" or low == "/help":
        cmds = ", ".join(sorted(list(SLASH_SKILL_MAP.keys()) + ["/learn", "/skills", "/imagine", "/search", "/upscale"]))
        return {
            "immediate_reply": (
                f"**Available Slash Commands:** `{cmds}`\n\n"
                + tool_list_skills()
                + "\n\nUse `/learn <preference or rule>` anytime to teach YGGDRASIL a permanent instinct."
            )
        }
    if low.startswith("/learn "):
        lesson = t[7:].strip()
        added, items = save_instinct(lesson, category="user")
        if not lesson:
            return {"immediate_reply": "Usage: `/learn <preference, rule, or lesson to remember>`"}
        msg = (
            f"Saved new instinct (#{len(items)}): **{lesson}**\n"
            "Hugin & Munin will apply this automatically in future turns."
            if added else f"That instinct is already saved: **{lesson}**"
        )
        return {"immediate_reply": msg}

    for cmd, (skill_name, hint) in SLASH_SKILL_MAP.items():
        if low == cmd or low.startswith(cmd + " "):
            rest = t[len(cmd):].strip() or hint
            skill_body = tool_load_skill(skill_name)
            return {
                "cleaned_text": rest,
                "skill_name": skill_name,
                "skill_context": f"[ACTIVE ECC PLAYBOOK: {skill_name}]\n{skill_body}\n[END PLAYBOOK — follow this methodology closely for the user's request]",
            }
    return {}


# ------------------------------------------------------------------ tool schemas
def build_ecc_tool_schemas() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "list_skills",
                "description": "List available ECC expert playbooks (planner, code-reviewer, python-reviewer, silent-failure-hunter, security-reviewer, tdd-guide, conversation-analyzer, deep-research, python-patterns).",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "load_skill",
                "description": "Load a specific ECC expert playbook on demand before tackling a complex coding, debugging, review, planning, research, or conversation-analysis task.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Skill name, e.g. 'planner', 'code-reviewer', 'silent-failure-hunter', 'conversation-analyzer'."}
                    },
                    "required": ["name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "save_instinct",
                "description": "Save a concise, reusable lesson learned, user preference, or recurring fix into persistent continuous-learning memory so YGGDRASIL remembers it in future sessions.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "lesson": {"type": "string", "description": "Short, actionable rule or preference (max 240 chars)."},
                        "category": {"type": "string", "description": "Category such as 'coding', 'style', 'workflow', 'personal', or 'general'."},
                    },
                    "required": ["lesson"],
                },
            },
        },
    ]
