"""The local web server behind the ARIZE desktop window and the phone app.

It only listens on 127.0.0.1, only answers requests addressed to that host, and every
API call must carry a secret token that is written into the page it serves. Other
websites open in your browser can't read that page, so they can't use the API.
"""

from __future__ import annotations

import json
import queue
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from itertools import count
from pathlib import Path

import httpx

from . import __version__
from .agent import Agent
from .config import Config, save_setting
from .llm import ChatModel, LLMError, make_model
from .memory import MemoryStore
from .tools import default_registry, folder_paths, make_context, mobile_registry

CONFIRM_TIMEOUT = 300  # seconds to wait for Allow / Deny before treating it as Deny
STATIC = {
    "/icon.png": ("arize.png", "image/png"),
    "/favicon.ico": ("arize.ico", "image/x-icon"),
    "/icon-192.png": ("icon-192.png", "image/png"),
    "/icon-512.png": ("icon-512.png", "image/png"),
    "/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json"),
    "/sw.js": ("sw.js", "text/javascript"),
}
MODEL_NAME = re.compile(r"^[A-Za-z0-9._:/-]{1,100}$")
CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; "
    "manifest-src 'self'; worker-src 'self'"
)


class ArizeApp:
    """Shared state: one assistant, one conversation at a time."""

    def __init__(self, cfg: Config, model: ChatModel | None = None, mobile: bool = False):
        self.cfg = cfg
        self.mobile = mobile
        self.token = secrets.token_urlsafe(24)
        self.memory = MemoryStore(cfg.memory_path)
        model = model or make_model(cfg)
        look = getattr(model, "look", None)
        vision = (lambda png, q: look(png, q, cfg.vision_model)) if look else None
        ctx = make_context(cfg, self.memory, self._confirm, vision=vision)
        self.agent = Agent(
            model,
            (mobile_registry if mobile else default_registry)(ctx),
            self.memory,
            cfg.max_steps,
            on_event=self._on_event,
            think=cfg.think,
            # Unrestricted mode is a desktop feature; the phone edition never uses it.
            unrestricted=cfg.unrestricted and not mobile,
        )
        self.agent.user_name = cfg.user_name
        self.agent.personality = cfg.personality
        self.busy = threading.Lock()
        self.live = None
        if not mobile:
            from .live import LiveView

            self.live = LiveView(ctx.vision, cfg.live_interval, busy=self.busy)
            self.agent.live = self.live
            if cfg.live_view:
                self.live.start()
        self.last_seen = time.monotonic()
        self._events: queue.Queue | None = None
        self._pending: dict[str, list] = {}  # confirm id -> [threading.Event, allowed]
        self._ids = count(1)

    # --- called from the agent's thread -------------------------------------

    def _emit(self, event: dict) -> None:
        if self._events is not None:
            self._events.put(event)

    def _on_event(self, kind: str, name: str, text: str) -> None:
        if kind == "tool":
            self._emit({"type": "tool", "name": name, "args": text})
        else:
            ok = not text.startswith("Error:")
            self._emit({"type": "result", "name": name, "ok": ok, "preview": text[:300]})

    def _confirm(self, description: str) -> bool:
        cid = str(next(self._ids))
        waiter = [threading.Event(), False]
        self._pending[cid] = waiter
        self._emit({"type": "confirm", "id": cid, "text": description})
        waiter[0].wait(CONFIRM_TIMEOUT)
        self._pending.pop(cid, None)
        return waiter[1]

    # --- called from request handlers ---------------------------------------

    def set_unrestricted(self, on: bool) -> None:
        self.cfg.unrestricted = on
        self.agent.set_unrestricted(on)
        save_setting("unrestricted", on, self.cfg.home / "config.toml")

    # --- the Settings panel ----------------------------------------------------

    @property
    def _ui_path(self):
        return self.cfg.home / "ui.json"

    def ui_settings(self) -> dict:
        try:
            data = json.loads(self._ui_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def settings(self) -> dict:
        c = self.cfg
        return {
            "ai": {
                "model": c.model,
                "vision_model": c.vision_model,
                "think": c.think,
                "context_length": c.context_length,
                "max_steps": self.agent.base_steps,
                "unrestricted": self.agent.unrestricted,
                "workspace": str(self.agent.tools.ctx.workspace),
                "godot_path": c.godot_path,
                "extra_folders": [str(f) for f in c.extra_folders],
                "control_minutes": c.control_minutes,
                "live_interval": c.live_interval,
                "user_name": c.user_name,
                "personality": c.personality,
            },
            "ui": self.ui_settings(),
            "mobile": self.mobile,
        }

    def apply_settings(self, changes: dict) -> dict[str, str]:
        """Apply and save the given settings. Returns {setting: problem} for any refused."""
        errors: dict[str, str] = {}
        agent, ctx, model = self.agent, self.agent.tools.ctx, self.agent.model

        def save(key, value):
            setattr(self.cfg, key, value)
            save_setting(key, value, self.cfg.home / "config.toml")

        for key, value in changes.items():
            try:
                if key == "ui":
                    if not isinstance(value, dict) or len(json.dumps(value)) > 20_000:
                        raise ValueError("bad appearance settings")
                    merged = {**self.ui_settings(), **value}
                    self._ui_path.parent.mkdir(parents=True, exist_ok=True)
                    self._ui_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
                elif key in ("model", "vision_model"):
                    value = str(value).strip()
                    if not (MODEL_NAME.match(value) or (key == "vision_model" and not value)):
                        raise ValueError("that isn't a valid model name")
                    if key == "model":
                        model.model = value
                    save(key, value)
                elif key == "think":
                    agent.think = bool(value)
                    if hasattr(model, "think"):
                        model.think = bool(value)
                    save(key, bool(value))
                elif key == "context_length":
                    value = int(value)
                    if not 2048 <= value <= 262144:
                        raise ValueError("must be between 2048 and 262144")
                    if hasattr(model, "context_length"):
                        model.context_length = value
                    save(key, value)
                elif key == "max_steps":
                    value = int(value)
                    if not 0 <= value <= 10000:
                        raise ValueError("must be between 0 (no limit) and 10000")
                    agent.set_max_steps(value)
                    save(key, value)
                elif key == "unrestricted":
                    if self.mobile:
                        raise ValueError("unrestricted mode is only on the desktop")
                    self.set_unrestricted(bool(value))
                elif key == "workspace":
                    path = Path(str(value)).expanduser()
                    if not path.is_dir():
                        raise ValueError("that folder doesn't exist")
                    ctx.workspace = path.resolve()
                    save(key, str(value))
                elif key == "godot_path":
                    value = str(value).strip()
                    if value and not Path(value).expanduser().is_file():
                        raise ValueError("no program at that path")
                    ctx.godot_path = value
                    save(key, value)
                elif key == "extra_folders":
                    if not isinstance(value, list) or len(value) > 100:
                        raise ValueError("expected a list of folders")
                    folders = [str(v).strip() for v in value if str(v).strip()]
                    missing = [f for f in folders if not Path(f).expanduser().is_dir()]
                    if missing:
                        raise ValueError("these folders don't exist: " + ", ".join(missing))
                    ctx.extra_folders = folder_paths(folders)
                    save(key, folders)
                elif key == "control_minutes":
                    value = float(value)
                    if not 1 <= value <= 480:
                        raise ValueError("must be between 1 and 480 minutes")
                    ctx.control_minutes = value
                    save(key, value)
                elif key == "live_interval":
                    value = float(value)
                    if not 2 <= value <= 300:
                        raise ValueError("must be between 2 and 300 seconds")
                    if self.live is not None:
                        self.live.interval = value
                    save(key, value)
                elif key in ("user_name", "personality"):
                    value = str(value)
                    if len(value) > (60 if key == "user_name" else 4000):
                        raise ValueError("that's too long")
                    setattr(agent, key, value)
                    save(key, value)
                else:
                    raise ValueError("unknown setting")
            except (TypeError, ValueError) as exc:
                errors[key] = str(exc)
        return errors

    def vision_test(self) -> dict:
        """Settings > AI > Test screen vision: screenshot, ask the model, report exactly."""
        from .tools import ToolError, screen

        model = self.cfg.vision_model or self.cfg.model
        vision = self.agent.tools.ctx.vision
        if self.mobile or vision is None:
            return {"ok": False, "model": model, "error": "Screen vision isn't available here."}
        start = time.monotonic()
        try:
            png = screen.screenshot_png()
        except ToolError as exc:
            return {"ok": False, "model": model, "step": "screenshot", "error": str(exc)}
        try:
            answer = vision(png, "Describe what is on this screen in one or two sentences.")
        except LLMError as exc:
            return {"ok": False, "model": model, "step": "model", "error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - show anything that goes wrong
            return {
                "ok": False, "model": model, "step": "model",
                "error": f"{type(exc).__name__}: {exc}",
            }  # fmt: skip
        answer = answer.strip()
        seconds = round(time.monotonic() - start, 1)
        if not answer:
            return {
                "ok": False, "model": model, "step": "model", "seconds": seconds,
                "error": f"{model} gave no answer, so it probably can't see images. "
                "Choose a vision model such as qwen3-vl:8b.",
            }  # fmt: skip
        return {"ok": True, "model": model, "answer": answer, "seconds": seconds}

    def stop(self) -> None:
        """The Stop button: stop at the next safe point and deny anything waiting."""
        self.agent.stop()
        for waiter in list(self._pending.values()):
            waiter[1] = False
            waiter[0].set()

    # --- models (Ollama only) -----------------------------------------------

    def _ollama(self) -> httpx.Client:
        root = self.cfg.base_url.rstrip("/").removesuffix("/v1")
        return httpx.Client(base_url=root, timeout=httpx.Timeout(30, read=None))

    def models(self) -> dict:
        try:
            with self._ollama() as client:
                tags = client.get("/api/tags").json().get("models", [])
        except (httpx.HTTPError, ValueError) as exc:
            return {"current": self.cfg.model, "installed": [], "error": str(exc)}
        installed = [{"name": m["name"], "size_gb": round(m.get("size", 0) / 1e9, 1)} for m in tags]
        return {"current": self.cfg.model, "installed": installed}

    def select_model(self, name: str) -> None:
        self.cfg.model = name
        self.agent.model.model = name
        save_setting("model", name, self.cfg.home / "config.toml")

    def pull_model(self, name: str):
        """Download a model with Ollama, yielding progress events."""
        with self._ollama() as client:
            with client.stream("POST", "/api/pull", json={"model": name}) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    yield {"error": resp.text[:300]}
                    return
                for line in resp.iter_lines():
                    if line.strip():
                        yield json.loads(line)

    def answer_confirm(self, cid: str, allow: bool) -> bool:
        waiter = self._pending.get(cid)
        if waiter is None:
            return False
        waiter[1] = bool(allow)
        waiter[0].set()
        return True

    def chat(self, message: str):
        """Yield events for one message: token, tool, result, confirm, then done or error."""
        events: queue.Queue = queue.Queue()
        self._events = events

        def work():
            try:
                text = self.agent.ask(
                    message, on_token=lambda t: events.put({"type": "token", "text": t})
                )
                events.put({"type": "done", "text": text})
            except LLMError as exc:
                self.agent.history.pop()  # forget the unanswered message so it can be retried
                events.put({"type": "error", "text": str(exc)})
            except Exception as exc:  # noqa: BLE001 - show any failure in the window
                events.put({"type": "error", "text": f"{type(exc).__name__}: {exc}"})
            finally:
                if not self.mobile:
                    from .tools import screen

                    screen.restore_self()  # bring ARIZE's window back if a look hid it

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        try:
            while True:
                event = events.get()
                yield event
                if event["type"] in {"done", "error"}:
                    break
        finally:
            # If the window went away mid-answer, deny anything still waiting.
            for waiter in list(self._pending.values()):
                waiter[0].set()
            worker.join(timeout=1)
            self._events = None


class Handler(BaseHTTPRequestHandler):
    app: ArizeApp  # set by make_server
    server_version = "ARIZE"

    def log_message(self, *args):  # keep the console quiet
        pass

    # --- helpers ------------------------------------------------------------

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, code: int = 200) -> None:
        self._send(code, json.dumps(data).encode(), "application/json")

    def _host_ok(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _token_ok(self) -> bool:
        return secrets.compare_digest(self.headers.get("X-Arize-Token", ""), self.app.token)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        data = json.loads(self.rfile.read(min(length, 1_000_000)))
        return data if isinstance(data, dict) else {}

    # --- routes -------------------------------------------------------------

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, b"Forbidden", "text/plain")
        path = self.path.split("?")[0]
        if path == "/":
            name = "mobile.html" if self.app.mobile else "index.html"
            page = _static(name).decode().replace("__ARIZE_TOKEN__", self.app.token)
            return self._send(
                200, page.encode(), "text/html; charset=utf-8", {"Content-Security-Policy": CSP}
            )
        if path in STATIC:
            name, ctype = STATIC[path]
            return self._send(200, _static(name), ctype)
        if path == "/api/health":  # lets a second launch find the running app
            return self._json({"app": "arize", "version": __version__})
        if not self._token_ok():
            return self._send(403, b"Forbidden", "text/plain")
        self.app.last_seen = time.monotonic()
        if path == "/api/ping":
            return self._json({"ok": True})
        if path == "/api/info":
            cfg = self.app.cfg
            tools = sorted(self.app.agent.tools.tools)
            return self._json(
                {
                    "version": __version__,
                    "model": cfg.model,
                    "think": cfg.think,
                    "tools": tools,
                    "unrestricted": self.app.agent.unrestricted,
                }
            )
        if path == "/api/update/check":
            from . import updater

            return self._json(updater.check(self.app.cfg.update_repo))
        if path == "/api/models":
            return self._json(self.app.models())
        if path == "/api/settings":
            return self._json(self.app.settings())
        if path == "/api/live":
            live = self.app.live
            return self._json(live.state() if live else {"on": False, "available": False})
        if path == "/api/live/frame":
            frame = self.app.live.frame if self.app.live else b""
            if not frame:
                return self._send(204, b"", "image/jpeg")
            return self._send(200, frame, "image/jpeg")
        if path == "/api/memories":
            mems = self.app.memory.all()
            return self._json([{"id": m.id, "text": m.text, "created": m.created} for m in mems])
        self._send(404, b"Not found", "text/plain")

    def do_POST(self):
        if not (self._host_ok() and self._token_ok()):
            return self._send(403, b"Forbidden", "text/plain")
        self.app.last_seen = time.monotonic()
        try:
            body = self._body()
        except ValueError:
            return self._json({"error": "bad JSON"}, 400)
        path = self.path.split("?")[0]
        if path == "/api/chat":
            return self._chat(str(body.get("message", "")).strip())
        if path == "/api/confirm":
            ok = self.app.answer_confirm(str(body.get("id")), bool(body.get("allow")))
            return self._json({"ok": ok})
        if path == "/api/settings":
            errors = self.app.apply_settings(body)
            return self._json({"ok": not errors, "errors": errors, "settings": self.app.settings()})
        if path == "/api/vision/test":
            return self._json(self.app.vision_test())
        if path == "/api/live":
            live = self.app.live
            if live is None:
                return self._json({"error": "Live view is only in the desktop app"}, 403)
            on = bool(body.get("on"))
            if on:
                live.start()
            else:
                live.stop()
            self.app.cfg.live_view = on
            save_setting("live_view", on, self.app.cfg.home / "config.toml")
            return self._json(live.state())
        if path == "/api/games/folders":
            from .tools import games

            found = [] if self.app.mobile else [str(f) for f in games.game_folders()]
            return self._json({"folders": found})
        if path == "/api/update":
            if self.app.mobile:
                return self._json({"error": "On the phone, run the install command in Termux"}, 403)
            return self._update()
        if path == "/api/unrestricted":
            if self.app.mobile:
                return self._json({"error": "Unrestricted mode is only on the desktop"}, 403)
            self.app.set_unrestricted(bool(body.get("on")))
            return self._json({"ok": True, "unrestricted": self.app.agent.unrestricted})
        if path == "/api/stop":
            self.app.stop()
            return self._json({"ok": True})
        if path == "/api/models/select":
            name = str(body.get("name", ""))
            if not MODEL_NAME.match(name):
                return self._json({"error": "bad model name"}, 400)
            self.app.select_model(name)
            return self._json({"ok": True, "model": name})
        if path == "/api/models/pull":
            name = str(body.get("name", ""))
            if not MODEL_NAME.match(name):
                return self._json({"error": "bad model name"}, 400)
            return self._stream(self.app.pull_model(name))
        if path == "/api/new":
            with self.app.busy:
                self.app.agent.reset()
            return self._json({"ok": True})
        if path == "/api/shutdown":  # used by a newer version replacing this one
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return self._json({"ok": True})
        if path == "/api/memories/delete":
            return self._json({"ok": self.app.memory.forget(int(body.get("id", 0)))})
        self._send(404, b"Not found", "text/plain")

    def _stream(self, events) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            for event in events:
                self.wfile.write((json.dumps(event) + "\n").encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except httpx.HTTPError as exc:
            self.wfile.write((json.dumps({"error": str(exc)}) + "\n").encode())
        self.close_connection = True

    def _update(self) -> None:
        """Install the newest ARIZE, then start it: it takes over from this server."""
        from . import updater

        if not self.app.busy.acquire(blocking=False):
            return self._json({"error": "Wait until ARIZE finishes answering"}, 409)
        ok = False
        try:

            def events():
                nonlocal ok
                for line in updater.install(self.app.cfg.update_repo):
                    ok = line == "OK"
                    yield {"line": line}
                if ok:
                    yield {"line": "Restarting ARIZE…", "restarting": True}

            self._stream(events())
        finally:
            self.app.busy.release()
        if ok:
            updater.restart_app(self.server.server_address[1])

    def _chat(self, message: str) -> None:
        if not message:
            return self._json({"error": "empty message"}, 400)
        if not self.app.busy.acquire(blocking=False):
            return self._json({"error": "ARIZE is still answering"}, 409)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            for event in self.app.chat(message):
                self.app.last_seen = time.monotonic()
                self.wfile.write((json.dumps(event) + "\n").encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self.app.busy.release()
        self.close_connection = True


def _static(name: str) -> bytes:
    return resources.files("arize_assistant").joinpath("web", name).read_bytes()


def make_server(app: ArizeApp, port: int = 0) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"app": app})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server


def stop_when_idle(server: ThreadingHTTPServer, app: ArizeApp, idle: float = 45) -> None:
    """Shut the server down once the window has been closed (no pings for ``idle`` seconds)."""

    def watch():
        while True:
            time.sleep(5)
            if time.monotonic() - app.last_seen > idle and not app.busy.locked():
                server.shutdown()
                return

    threading.Thread(target=watch, daemon=True).start()
