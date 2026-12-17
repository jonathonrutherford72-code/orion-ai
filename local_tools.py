"""
Local filesystem & command tools for ORION AI.

Permissions:
- READ (list_files, read_file, search_files): Runs automatically (read-only).
- WRITE & EXECUTE (edit_file, write_file, run_command): Always gated by an explicit
  user Allow / Deny approval prompt in the HUD before executing.
  File edits/writes save a backup in data/backups/ and syntax-check .py files before saving.
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"

BASE_DIR = Path(__file__).parent.resolve()
HOME = Path.home().resolve()
BACKUP_DIR = BASE_DIR / "data" / "backups"
BACKUP_DIR.mkdir(parents=True, exist_ok=True)

SKIP_SEARCH_DIRS = {
    "venv", ".venv", "__pycache__", ".git", "node_modules", "models", "bin", ".cache",
    "$Recycle.Bin", "System Volume Information", "Windows", "Program Files", "Program Files (x86)", "ProgramData",
}

MAX_READ_CHARS = 12000
MAX_LIST_ENTRIES = 120
MAX_SEARCH_MATCHES = 40
MAX_WRITE_CHARS = 200_000
MAX_CMD_OUTPUT = 8000
CMD_TIMEOUT_S = 60


def _resolve_path(raw_path: str) -> tuple[Path | None, str | None]:
    """Resolve any local path (with friendly aliases like orion, desktop, documents, downloads, home)."""
    p_str = (raw_path or "").strip()
    low = p_str.lower()
    if not p_str or low in (".", "orion", "orion-ai", "self", "code"):
        return BASE_DIR, None
    if low == "desktop":
        for r in (HOME / "OneDrive" / "Desktop", HOME / "Desktop"):
            if r.exists():
                return r.resolve(), None
    if low == "documents":
        for r in (HOME / "OneDrive" / "Documents", HOME / "Documents"):
            if r.exists():
                return r.resolve(), None
    if low == "downloads":
        if (HOME / "Downloads").exists():
            return (HOME / "Downloads").resolve(), None
    if low in ("home", "~"):
        return HOME, None

    p = Path(p_str).expanduser()
    if not p.is_absolute():
        p = BASE_DIR / p
    try:
        return p.resolve(), None
    except Exception as e:
        return None, f"Invalid path: {e}"


def _backup_file(target: Path) -> None:
    if target.exists() and target.is_file():
        stamp = time.strftime("%Y%m%d_%H%M%S")
        safe_name = f"{target.parent.name}_{target.name}".replace(":", "").replace("\\", "_").replace("/", "_")
        dst = BACKUP_DIR / f"{stamp}_{safe_name}.bak"
        try:
            shutil.copy2(target, dst)
        except Exception:
            pass


def _validate_syntax(target: Path, content: str) -> str | None:
    if target.suffix.lower() == ".py":
        try:
            compile(content, str(target.name), "exec")
        except SyntaxError as e:
            return f"SyntaxError in {target.name} (line {e.lineno}): {e.msg}. File was NOT saved—please fix and retry."
    return None


def tool_list_files(path: str = "") -> str:
    target, err = _resolve_path(path)
    if err:
        return err
    if not target.exists():
        return f"Path not found: {target}"
    if target.is_file():
        st = target.stat()
        return f"File: {target} ({st.st_size} bytes)"

    entries = []
    try:
        items = sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
    except Exception as e:
        return f"Could not list directory: {e}"

    for item in items[:MAX_LIST_ENTRIES]:
        if item.is_dir():
            tag = " [dir]" + (" (skipped in search)" if item.name in SKIP_SEARCH_DIRS else "")
            entries.append(f"{item.name}/{tag}")
        else:
            try:
                sz = item.stat().st_size
                sz_str = f"{sz/1024:.1f} KB" if sz >= 1024 else f"{sz} B"
            except Exception:
                sz_str = "?"
            entries.append(f"{item.name} ({sz_str})")

    more = f"\n... ({len(items) - MAX_LIST_ENTRIES} more items omitted)" if len(items) > MAX_LIST_ENTRIES else ""
    return f"Directory: {target}\n" + ("\n".join(entries) if entries else "(empty)") + more


def tool_read_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
    target, err = _resolve_path(path)
    if err:
        return err
    if not target.exists():
        return f"File not found: {target}"
    if target.is_dir():
        return f"'{target}' is a directory. Use list_files instead."

    try:
        raw = target.read_bytes()
    except Exception as e:
        return f"Could not read file: {e}"

    if b"\x00" in raw[:8192]:
        return f"'{target.name}' is a binary file ({len(raw)} bytes) and cannot be read as text."

    text = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        return f"Could not decode '{target.name}' as text."

    lines = text.splitlines()
    total_lines = len(lines)
    s = max(1, int(start_line or 1))
    e = min(total_lines, max(s, int(end_line or (s + 249))))
    if s > total_lines:
        return f"File: {target} only has {total_lines} lines (requested start_line={s}). You have reached the end of the file."

    numbered = []
    used = 0
    actual_end = s - 1
    truncated = False
    for i in range(s, e + 1):
        entry = f"{i}: {lines[i - 1]}"
        if numbered and (used + len(entry) + 1 > MAX_READ_CHARS):
            truncated = True
            break
        numbered.append(entry)
        used += len(entry) + 1
        actual_end = i

    body = "\n".join(numbered)
    if truncated or actual_end < total_lines:
        next_line = actual_end + 1
        footer = f"\n... [showing lines {s}-{actual_end} of {total_lines}; pass start_line={next_line} to read further, or use search_files to jump to a keyword]"
    else:
        footer = "\n[END OF FILE]"
    return f"File: {target} (lines {s}-{actual_end} of {total_lines})\n\n{body}{footer}"


def tool_search_files(query: str, path: str = "") -> str:
    q = (query or "").strip()
    if not q:
        return "Search query cannot be empty."
    target, err = _resolve_path(path)
    if err:
        return err
    if not target.exists():
        return f"Path not found: {target}"

    q_low = q.lower()
    matches = []

    def scan_file(f: Path):
        if len(matches) >= MAX_SEARCH_MATCHES:
            return
        try:
            if f.stat().st_size > 2 * 1024 * 1024:
                return
            raw = f.read_bytes()
            if b"\x00" in raw[:4096]:
                return
            txt = raw.decode("utf-8", errors="ignore")
        except Exception:
            return
        for idx, line in enumerate(txt.splitlines(), 1):
            if q_low in line.lower():
                rel = f.relative_to(target) if target.is_dir() else f.name
                matches.append(f"{rel}:{idx}: {line.strip()[:180]}")
                if len(matches) >= MAX_SEARCH_MATCHES:
                    return

    if target.is_file():
        scan_file(target)
    else:
        stack = [target]
        visited_files = 0
        while stack and len(matches) < MAX_SEARCH_MATCHES and visited_files < 1500:
            cur = stack.pop()
            try:
                children = list(cur.iterdir())
            except Exception:
                continue
            for item in children:
                if item.is_dir():
                    if item.name not in SKIP_SEARCH_DIRS:
                        stack.append(item)
                elif item.is_file():
                    visited_files += 1
                    if q_low in item.name.lower():
                        rel = item.relative_to(target)
                        matches.append(f"[filename match] {rel}")
                        if len(matches) >= MAX_SEARCH_MATCHES:
                            break
                    scan_file(item)

    if not matches:
        return f"No matches for '{q}' in {target}."
    return f"Matches for '{q}' in {target}:\n" + "\n".join(matches)


def tool_edit_file(path: str, target_text: str, replacement_text: str) -> str:
    """Replace an exact snippet in a local file (called only after user approves)."""
    target, err = _resolve_path(path)
    if err:
        return err
    if not target.exists() or not target.is_file():
        return f"File not found: {target}"
    if not target_text:
        return "target_text cannot be empty."

    try:
        current = target.read_text(encoding="utf-8")
    except Exception as e:
        return f"Could not read file for editing: {e}"

    count = current.count(target_text)
    if count == 0:
        return f"target_text was not found in {target.name}. Read the exact lines first with read_file."
    if count > 1:
        return f"target_text matched {count} places in {target.name}; include more surrounding lines to make it unique."

    updated = current.replace(target_text, replacement_text, 1)
    if len(updated) > MAX_WRITE_CHARS:
        return f"Updated file exceeds {MAX_WRITE_CHARS} character limit."

    syn_err = _validate_syntax(target, updated)
    if syn_err:
        return syn_err

    _backup_file(target)
    try:
        target.write_text(updated, encoding="utf-8")
    except Exception as e:
        return f"Failed to write {target}: {e}"
    return f"Edited {target} successfully (backup saved to data/backups/)."


def tool_write_file(path: str, content: str) -> str:
    """Create or overwrite a local file (called only after user approves)."""
    target, err = _resolve_path(path)
    if err:
        return err
    if content is None:
        return "content cannot be null."
    if len(content) > MAX_WRITE_CHARS:
        return f"Content exceeds {MAX_WRITE_CHARS} character limit."

    syn_err = _validate_syntax(target, content)
    if syn_err:
        return syn_err

    _backup_file(target)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except Exception as e:
        return f"Failed to write {target}: {e}"
    return f"Wrote {target} ({len(content)} chars; backup saved if file existed)."


def tool_run_command(command: str, cwd: str = "") -> str:
    """Execute a shell command (PowerShell on Windows, bash/sh on macOS & Linux; only after user approves)."""
    cmd_str = (command or "").strip()
    if not cmd_str:
        return "Command cannot be empty."
    work_dir, err = _resolve_path(cwd) if cwd else (BASE_DIR, None)
    if err or not work_dir or not work_dir.exists() or not work_dir.is_dir():
        work_dir = BASE_DIR

    if IS_WINDOWS:
        argv = ["powershell.exe", "-NoProfile", "-Command", cmd_str]
    else:
        shell = "/bin/bash" if Path("/bin/bash").exists() else "/bin/sh"
        argv = [shell, "-lc", cmd_str]

    try:
        proc = subprocess.run(
            argv,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=CMD_TIMEOUT_S,
            creationflags=subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0,
        )
        out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
        if len(out) > MAX_CMD_OUTPUT:
            out = out[:MAX_CMD_OUTPUT] + "\n... [output truncated]"
        return f"Exit code: {proc.returncode}\nWorking dir: {work_dir}\n\n{out or '(no output)'}"
    except subprocess.TimeoutExpired:
        return f"Command timed out after {CMD_TIMEOUT_S}s."
    except Exception as e:
        return f"Failed to run command: {e}"


def build_local_tool_schemas() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "list_files",
                "description": (
                    "List files and folders anywhere readable on the computer. "
                    "Pass 'orion' (or empty) for ORION's folder, 'desktop', 'documents', 'downloads', 'home', or any full path."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Folder path or alias."}
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read text/code from any readable file on the computer.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative path inside ORION or any full path on the computer."},
                        "start_line": {"type": "integer", "description": "First 1-based line number to read (default 1)."},
                        "end_line": {"type": "integer", "description": "Last 1-based line number to read (default 200)."},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Search filenames and text/code contents inside any readable folder on the computer.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Keyword or phrase to search for."},
                        "path": {"type": "string", "description": "Folder alias or full path."},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": (
                    "Make a targeted text replacement in a file on the computer. "
                    "The user will be prompted to Allow or Deny before the change is applied. Read the file first."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path (relative to ORION or full path)."},
                        "target_text": {"type": "string", "description": "Exact existing text to replace (must appear once)."},
                        "replacement_text": {"type": "string", "description": "New text to replace target_text with."},
                    },
                    "required": ["path", "target_text", "replacement_text"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": (
                    "Create or overwrite a file on the computer. "
                    "The user will be prompted to Allow or Deny before the file is written. Prefer edit_file for modifying existing files."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path (relative to ORION or full path)."},
                        "content": {"type": "string", "description": "Full file contents to write."},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "description": (
                    "Run a shell command or execute a script/program on the computer "
                    "(PowerShell on Windows, bash/sh on macOS & Linux). "
                    "The user will ALWAYS be shown the exact command and prompted to Allow or Deny before it runs."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Exact command line to execute."},
                        "cwd": {"type": "string", "description": "Optional working directory (alias or full path; defaults to ORION folder)."},
                    },
                    "required": ["command"],
                },
            },
        },
    ]
