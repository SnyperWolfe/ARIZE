"""The ``arize`` command."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .agent import Agent
from .config import Config, write_default_config
from .llm import LLMError, make_model
from .memory import MemoryStore
from .tools import ALL_TOOLS, default_registry, make_context

DIM, BOLD, CYAN, YELLOW, RESET = "\033[2m", "\033[1m", "\033[36m", "\033[33m", "\033[0m"
if sys.stdout is None or not sys.stdout.isatty():
    DIM = BOLD = CYAN = YELLOW = RESET = ""

HELP = """Commands:
  /new        start a fresh conversation (memories are kept)
  /memories   list what ARIZE remembers
  /forget N   delete memory #N
  /help       show this help
  /quit       leave (or press Ctrl+D)"""


def ask_user(description: str) -> bool:
    print(f"\n{YELLOW}ARIZE wants to:{RESET} {description}")
    try:
        return input(f"{YELLOW}Allow? [y/N]{RESET} ").strip().lower() in {"y", "yes"}
    except EOFError:
        return False


_after_tool = False


def stream_token(text: str) -> None:
    global _after_tool
    if _after_tool:
        print(f"\n{BOLD}{CYAN}ARIZE ›{RESET} ", end="")
        _after_tool = False
    print(text, end="", flush=True)


def show_event(kind: str, name: str, text: str) -> None:
    global _after_tool
    _after_tool = True
    if kind == "tool":
        print()
        try:
            args = json.loads(text)
            shown = ", ".join(f"{k}={v!r}" for k, v in args.items())
        except ValueError:
            shown = text
        if len(shown) > 120:
            shown = shown[:117] + "..."
        print(f"{DIM}  ↳ {name}({shown}){RESET}")
    elif text.startswith("Error:"):
        print(f"{DIM}    {text.splitlines()[0][:150]}{RESET}")


def build_agent(cfg: Config, yes: bool = False) -> Agent:
    memory = MemoryStore(cfg.memory_path)
    model = make_model(cfg)
    ctx = make_context(
        cfg,
        memory,
        ask_user,
        vision=lambda png, q: model.look(png, q, cfg.vision_model),
        confirm_actions=cfg.confirm_actions and not yes,
    )
    agent = Agent(
        model,
        default_registry(ctx),
        memory,
        cfg.max_steps,
        on_event=show_event,
        think=cfg.think,
        unrestricted=cfg.unrestricted,
    )
    agent.user_name = cfg.user_name
    agent.personality = cfg.personality
    return agent


def print_memories(memory: MemoryStore) -> None:
    items = memory.all()
    if not items:
        print("ARIZE doesn't remember anything yet.")
    for m in items:
        print(f"  #{m.id}  {m.text}  {DIM}({m.created[:10]}){RESET}")


def chat(agent: Agent, cfg: Config) -> int:
    print(f"{BOLD}{CYAN}ARIZE{RESET} {DIM}v{__version__} · {cfg.model} · /help for commands{RESET}")
    if agent.unrestricted:
        print(f"{YELLOW}Unrestricted mode is on: ARIZE won't ask before acting.{RESET}")
    while True:
        try:
            line = input(f"\n{BOLD}you ›{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line.partition(" ")
            if cmd in {"/quit", "/exit"}:
                return 0
            elif cmd == "/new":
                agent.reset()
                print("Started a new conversation.")
            elif cmd == "/memories":
                print_memories(agent.memory)
            elif cmd == "/forget" and arg.strip().isdigit():
                ok = agent.memory.forget(int(arg))
                print("Forgotten." if ok else f"There is no memory #{arg.strip()}.")
            else:
                print(HELP)
            continue
        print(f"\n{BOLD}{CYAN}ARIZE ›{RESET} ", end="", flush=True)
        try:
            agent.ask(line, on_token=stream_token)
            print()
        except LLMError as exc:
            agent.history.pop()  # drop the unanswered message so you can retry
            print(f"{YELLOW}{exc}{RESET}")
            continue
        except KeyboardInterrupt:
            print(f"\n{DIM}(stopped){RESET}")
            continue


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="arize", description="ARIZE — your private AI assistant with tools and memory."
    )
    parser.add_argument("--version", action="version", version=f"arize {__version__}")
    parser.add_argument("--model", help="model name to use for this run")
    parser.add_argument(
        "--yes", action="store_true", help="don't ask before writing files or running commands"
    )
    sub = parser.add_subparsers(dest="command")
    p_ask = sub.add_parser("ask", help="ask one question and exit")
    p_ask.add_argument("question", nargs="+")
    sub.add_parser("init", help="create ~/.arize/config.toml")
    p_mem = sub.add_parser("memory", help="see or change what ARIZE remembers")
    p_mem.add_argument(
        "action", choices=["list", "add", "forget", "clear"], nargs="?", default="list"
    )
    p_mem.add_argument("value", nargs="*")
    sub.add_parser("tools", help="list the tools ARIZE can use")
    p_app = sub.add_parser("app", help="open ARIZE in its own window")
    p_app.add_argument("--port", type=int, default=8765)
    p_app.add_argument("--no-window", action="store_true", help="only start the server")
    p_app.add_argument("--replace", action="store_true", help=argparse.SUPPRESS)
    sub.add_parser("update", help="update ARIZE to the newest version from GitHub")
    sub.add_parser("shortcut", help="put an ARIZE icon on the desktop and in the Start menu")
    p_mob = sub.add_parser("mobile", help="run the phone edition (Android, in Termux)")
    p_mob.add_argument("--port", type=int, default=8765)
    p_mob.add_argument("--no-open", action="store_true", help="don't open the app in Chrome")
    args = parser.parse_args(argv)

    if args.command == "mobile":
        from .mobile import run_mobile

        return run_mobile(port=args.port, open_ui=not args.no_open)

    if args.command == "init":
        path = write_default_config(force=False)
        print(f"Settings file: {path}")
        return 0

    cfg = Config.load()
    if args.model:
        cfg.model = args.model

    if args.command == "app":
        from .desktop import run_app

        return run_app(cfg, port=args.port, open_ui=not args.no_window, replace=args.replace)

    if args.command == "update":
        from . import updater

        info = updater.check(cfg.update_repo)
        if info.get("error"):
            print(f"Couldn't check for updates: {info['error']}", file=sys.stderr)
            return 1
        if not info["newer"]:
            print(f"ARIZE {info['current']} is up to date.")
            return 0
        print(f"Updating ARIZE {info['current']} -> {info['latest']}…")
        last = ""
        for line in updater.install(cfg.update_repo):
            print(f"{DIM}{line}{RESET}")
            last = line
        if last != "OK":
            print("The update failed: see the messages above.", file=sys.stderr)
            return 1
        print(f"Updated to ARIZE {info['latest']}. Close and reopen ARIZE to use it.")
        return 0

    if args.command == "shortcut":
        from .desktop import create_shortcuts

        for path in create_shortcuts():
            print(f"Created {path}")
        print("Double-click the ARIZE icon to open it.")
        return 0

    if args.command == "tools":
        for t in ALL_TOOLS:
            print(f"  {BOLD}{t.name}{RESET}  {t.description}")
        return 0

    if args.command == "memory":
        memory = MemoryStore(cfg.memory_path)
        text = " ".join(args.value)
        if args.action == "add":
            if not text:
                parser.error("memory add needs some text")
            print(f"Saved #{memory.add(text).id}")
        elif args.action == "forget":
            if not text.isdigit():
                parser.error("memory forget needs a number, e.g. arize memory forget 3")
            print("Forgotten." if memory.forget(int(text)) else f"There is no memory #{text}.")
        elif args.action == "clear":
            for m in memory.all():
                memory.forget(m.id)
            print("All memories deleted.")
        else:
            print_memories(memory)
        return 0

    write_default_config()
    agent = build_agent(cfg, yes=args.yes)
    if args.command == "ask":
        try:
            print(agent.ask(" ".join(args.question)))
        except LLMError as exc:
            print(exc, file=sys.stderr)
            return 1
        return 0
    return chat(agent, cfg)


if __name__ == "__main__":
    sys.exit(main())
