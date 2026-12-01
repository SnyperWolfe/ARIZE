"""Clear errors when ARIZE can't see the screen, and the Test screen vision button."""

import json

import httpx
import pytest
from test_arize import (  # noqa: F401 - fixtures are found by name
    FakeDesktop,
    app_server,
    make_ctx,
    memory,
    screen,
)

from arize_assistant.llm import LLMError, OllamaModel


def _ollama(handler):
    m = OllamaModel("http://localhost:11434/v1", "qwen3:8b")
    m._http = httpx.Client(
        base_url="http://localhost:11434", transport=httpx.MockTransport(handler)
    )
    return m


def _show_handler(models, calls):
    def handler(request):
        body = json.loads(request.content)
        calls.append((request.url.path, body.get("model")))
        if request.url.path == "/api/show":
            if body["model"] not in models:
                return httpx.Response(404, json={"error": "model not found"})
            caps = models[body["model"]]
            return httpx.Response(200, json={} if caps is None else {"capabilities": caps})
        return httpx.Response(200, json={"message": {"content": "A code editor at (500, 400)."}})

    return handler


def test_model_that_cannot_see_gets_a_clear_fix():
    calls = []
    m = _ollama(_show_handler({"qwen3:8b": ["completion", "tools"]}, calls))
    with pytest.raises(LLMError, match="can't see images.*qwen3-vl:8b"):
        m.look(b"png", "what?", "")
    assert ("/api/chat", "qwen3:8b") not in calls  # didn't waste a call on it


def test_missing_vision_model_says_how_to_download_it():
    m = _ollama(_show_handler({}, []))
    with pytest.raises(LLMError, match="ollama pull qwen3-vl:8b"):
        m.look(b"png", "what?", "qwen3-vl:8b")


def test_vision_model_is_checked_once_then_used():
    calls = []
    m = _ollama(_show_handler({"qwen3-vl:8b": ["completion", "vision", "tools"]}, calls))
    assert m.look(b"png", "what?", "qwen3-vl:8b") == "A code editor at (500, 400)."
    m.look(b"png", "again?", "qwen3-vl:8b")
    assert [c for c in calls if c[0] == "/api/show"] == [("/api/show", "qwen3-vl:8b")]


def test_older_ollama_without_capabilities_still_works():
    m = _ollama(_show_handler({"llava:7b": None}, []))
    assert m.look(b"png", "what?", "llava:7b").startswith("A code editor")


def test_look_at_screen_passes_the_exact_problem_on(screen):  # noqa: F811
    ctx, reg, _, _ = screen

    def cannot_see(png, q):
        raise LLMError("The model qwen3:8b can't see images. In Settings > AI, ...")

    ctx.vision = cannot_see
    out = reg.call("look_at_screen", "{}")
    assert out.startswith("Error: Looking at the screen failed: The model qwen3:8b can't see")

    ctx.vision = lambda png, q: "   "
    assert "gave no answer" in reg.call("look_at_screen", "{}")


def test_vision_test_button(app_server, monkeypatch):  # noqa: F811
    from arize_assistant.tools import screen as screen_mod

    app, _, client, _ = app_server
    monkeypatch.setattr(screen_mod, "_desktop", FakeDesktop())
    ctx = app.agent.tools.ctx

    ctx.vision = lambda png, q: "A Godot editor with a scene open."
    r = client.post("/api/vision/test").json()
    assert r["ok"] and r["answer"] == "A Godot editor with a scene open." and "seconds" in r

    def broken(png, q):
        raise LLMError("The model qwen3-vl:8b isn't downloaded. In PowerShell run: ollama pull")

    ctx.vision = broken
    r = client.post("/api/vision/test").json()
    assert not r["ok"] and r["step"] == "model" and "isn't downloaded" in r["error"]

    class NoScreen(FakeDesktop):
        def screenshot(self):
            raise OSError("screen capture blocked")

    monkeypatch.setattr(screen_mod, "_desktop", NoScreen())
    r = client.post("/api/vision/test").json()
    assert not r["ok"] and r["step"] == "screenshot" and "screen capture blocked" in r["error"]
