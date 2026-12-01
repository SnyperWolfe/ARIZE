"""File and shell tools. Writing and running commands ask the user first."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .base import Tool, ToolContext, ToolError

MAX_READ = 200_000


def read_file(ctx: ToolContext, path: str) -> str:
    p = ctx.resolve(path)
    if not p.is_file():
        raise ToolError(f"{path} is not a file")
    data = p.read_bytes()[:MAX_READ]
    if b"\0" in data[:4096]:
        raise ToolError(f"{path} looks like a binary file")
    return data.decode("utf-8", errors="replace")


def list_folder(ctx: ToolContext, path: str = ".") -> str:
    p = ctx.resolve(path)
    if not p.is_dir():
        raise ToolError(f"{path} is not a folder")
    entries = sorted(p.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
    lines = [e.name + ("/" if e.is_dir() else "") for e in entries[:500]]
    if len(entries) > 500:
        lines.append(f"... and {len(entries) - 500} more")
    return "\n".join(lines) or "(empty folder)"


def write_file(ctx: ToolContext, path: str, content: str, append: bool = False) -> str:
    p = ctx.resolve(path)
    verb = "Append to" if append else ("Overwrite" if p.exists() else "Create")
    ctx.allow(f"{verb} file {p} ({len(content)} characters)")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a" if append else "w", encoding="utf-8") as fh:
        fh.write(content)
    return f"Wrote {len(content)} characters to {p}"


def edit_file(
    ctx: ToolContext, path: str, old_text: str, new_text: str, replace_all: bool = False
) -> str:
    p = ctx.resolve(path)
    if not p.is_file():
        raise ToolError(f"{path} is not a file. Create it with write_file.")
    text = p.read_text(encoding="utf-8", errors="replace")
    count = text.count(old_text) if old_text else 0
    if count == 0:
        raise ToolError(
            "old_text wasn't found in the file. Read the file again and copy the exact text, "
            "including spaces and indentation."
        )
    if count > 1 and not replace_all:
        raise ToolError(
            f"old_text appears {count} times. Include more surrounding lines so it's unique, "
            "or set replace_all."
        )
    ctx.allow(f"Edit file {p} (replace {count} place{'s' if count > 1 else ''})")
    p.write_text(text.replace(old_text, new_text), encoding="utf-8")
    return f"Edited {p}: replaced {count} place{'s' if count > 1 else ''}"


MAX_DOWNLOAD = 500 * 1024 * 1024


def download_file(ctx: ToolContext, url: str, path: str) -> str:
    if urlparse(url).scheme not in {"http", "https"}:
        raise ToolError("Only http and https links can be downloaded")
    p = ctx.resolve(path)
    ctx.allow(f"Download {url}\n    to {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    try:
        with httpx.stream("GET", url, timeout=60, follow_redirects=True) as resp:
            resp.raise_for_status()
            with p.open("wb") as fh:
                for chunk in resp.iter_bytes():
                    size += len(chunk)
                    if size > MAX_DOWNLOAD:
                        raise ToolError("The download is bigger than 500 MB, so it was stopped")
                    fh.write(chunk)
    except httpx.HTTPError as exc:
        p.unlink(missing_ok=True)
        raise ToolError(f"Download failed: {exc}") from exc
    except ToolError:
        p.unlink(missing_ok=True)
        raise
    return f"Downloaded {size / 1024:.0f} KB to {p}"


def _folder(ctx: ToolContext, folder: str) -> Path:
    p = ctx.resolve(folder or ".")
    if not p.is_dir():
        raise ToolError(f"{folder} is not a folder")
    return p


def run_command(ctx: ToolContext, command: str, timeout: int = 60, folder: str = ".") -> str:
    cwd = _folder(ctx, folder)
    ctx.allow(f"Run command in {cwd}:\n    {command}")
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=max(1, min(int(timeout), 1800)),
        )
    except subprocess.TimeoutExpired:
        raise ToolError(
            f"Command timed out after {timeout}s. For servers or apps that keep running, "
            "use start_program."
        ) from None
    out = f"exit code: {proc.returncode}\n"
    if proc.stdout:
        out += f"--- output ---\n{proc.stdout}"
    if proc.stderr:
        out += f"--- errors ---\n{proc.stderr}"
    return out


# Programs started with start_program, by process id, so they can be stopped later.
_programs: dict[int, tuple[subprocess.Popen, Path]] = {}


def start_program(ctx: ToolContext, command: str, folder: str = ".") -> str:
    cwd = _folder(ctx, folder)
    ctx.allow(f"Start a program that keeps running, in {cwd}:\n    {command}")
    logs = Path(tempfile.gettempdir()) / "arize-programs"
    logs.mkdir(exist_ok=True)
    log = logs / f"program-{int(time.time() * 1000)}.log"
    out = log.open("wb")
    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(
        command, shell=True, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, **kwargs
    )
    out.close()
    _programs[proc.pid] = (proc, log)
    time.sleep(3)  # let it start, so early errors (or the server address) show up
    first = log.read_text(encoding="utf-8", errors="replace")[-3000:]
    state = (
        f"It already stopped, with exit code {proc.returncode}."
        if proc.poll() is not None
        else "It's running."
    )
    return f"Started (id {proc.pid}). {state}\n--- first output ---\n{first or '(nothing yet)'}"


def stop_program(ctx: ToolContext, program_id: int) -> str:
    entry = _programs.pop(int(program_id), None)
    if entry is None:
        raise ToolError(f"No program with id {program_id} was started by ARIZE")
    proc, log = entry
    if proc.poll() is None:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False
            )
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    last = log.read_text(encoding="utf-8", errors="replace")[-1500:]
    return f"Stopped program {program_id}.\n--- last output ---\n{last or '(none)'}"


TOOLS = [
    Tool(
        "read_file",
        "Read a text file. Paths are relative to the user's workspace folder.",
        {"path": {"type": "string", "description": "File path"}},
        read_file,
        ["path"],
    ),
    Tool(
        "list_folder",
        "List the files and folders inside a folder.",
        {"path": {"type": "string", "description": "Folder path, default '.'"}},
        list_folder,
    ),
    Tool(
        "write_file",
        "Create or overwrite a text file (the user is asked to approve).",
        {
            "path": {"type": "string", "description": "File path"},
            "content": {"type": "string", "description": "Full text to write"},
            "append": {"type": "boolean", "description": "Add to the end instead of replacing"},
        },
        write_file,
        ["path", "content"],
    ),
    Tool(
        "edit_file",
        "Change part of an existing text file: replace old_text (copied exactly from the "
        "file) with new_text. Better than rewriting a whole file.",
        {
            "path": {"type": "string", "description": "File path"},
            "old_text": {"type": "string", "description": "Exact text to replace"},
            "new_text": {"type": "string", "description": "Text to put in its place"},
            "replace_all": {"type": "boolean", "description": "Replace every occurrence"},
        },
        edit_file,
        ["path", "old_text", "new_text"],
    ),
    Tool(
        "download_file",
        "Download a file (image, sound, archive, ...) from the web and save it.",
        {
            "url": {"type": "string", "description": "http(s) link"},
            "path": {"type": "string", "description": "Where to save it"},
        },
        download_file,
        ["url", "path"],
    ),
    Tool(
        "run_command",
        "Run a shell command and return its output when it finishes (the user is asked to "
        "approve). For servers or apps that keep running, use start_program instead.",
        {
            "command": {"type": "string", "description": "Shell command"},
            "folder": {"type": "string", "description": "Folder to run it in, default '.'"},
            "timeout": {"type": "integer", "description": "Seconds before giving up, default 60"},
        },
        run_command,
        ["command"],
    ),
]

# Desktop only: programs that keep running in the background (dev servers, games, apps).
BUILD_TOOLS = [
    Tool(
        "start_program",
        "Start a program that keeps running (a web server, a game, an app) without waiting "
        "for it to finish. Returns its id and first output.",
        {
            "command": {"type": "string", "description": "Shell command"},
            "folder": {"type": "string", "description": "Folder to run it in, default '.'"},
        },
        start_program,
        ["command"],
    ),
    Tool(
        "stop_program",
        "Stop a program started with start_program.",
        {"program_id": {"type": "integer", "description": "The id start_program gave"}},
        stop_program,
        ["program_id"],
    ),
]
