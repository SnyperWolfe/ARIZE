"""Clear errors when ARIZE can't see the screen, and the Test screen vision button."""

import json

import httpx
import pytest
from test_arize import (  # noqa: F401 - fixtures are found by name
    FakeDesktop,
    ScriptedModel,
    app_server,
    call,
    make_ctx,
    memory,
    screen,
)

from arize_assistant.agent import CANT_SEE, SCREEN_QUESTION, Agent
from arize_assistant.llm import LLMError, OllamaModel, Reply
from arize_assistant.tools import mobile_registry

# --- she looks instead of saying "I can't see your screen" --------------------------------


@pytest.mark.parametrize(
    "msg",
    [
        "do you see godot open?", "What's on my screen?", "can you see this",
        "look at my screen and tell me what's wrong", "what am I looking at",
        "Take a screenshot", "is the game running on the monitor?",
        "Is Godot open on my PC?",
    ],
)  # fmt: skip
def test_screen_questions_are_recognised(msg):
    assert SCREEN_QUESTION.search(msg)


@pytest.mark.parametrize("msg", ["hi", "write a poem", "what's the weather", "fix my code"])
def test_other_messages_dont_trigger_a_look(msg):
    assert not SCREEN_QUESTION.search(msg)


@pytest.mark.parametrize(
    "text",
    [
        "I'm sorry, but I can't see your screen.", "I cannot view your display.",
        "I don't have the ability to see your screen.",
        "It seems there was an issue with looking at your screen.",
    ],
)  # fmt: skip
def test_cant_see_replies_are_recognised(text):
    assert CANT_SEE.search(text)


def test_looks_first_for_screen_questions(screen, memory):  # noqa: F811
    ctx, reg, _, _ = screen
    ctx.vision = lambda png, q: "Godot is open with Main.tscn at (500, 400)."
    model = ScriptedModel([Reply("Yes: Godot is open with Main.tscn.")])
    events = []
    agent = Agent(model, reg, memory, on_event=lambda *e: events.append(e[:2]))
    assert agent.ask("What's on my screen right now?") == "Yes: Godot is open with Main.tscn."
    sent = model.calls[0][0]
    assert sent[-1]["role"] == "tool" and "Godot is open" in sent[-1]["content"]
    assert sent[-2]["tool_calls"][0]["function"]["name"] == "look_at_screen"
    assert events == [("tool", "look_at_screen"), ("result", "look_at_screen")]
    assert len(model.calls) == 1


def test_false_cant_see_is_corrected(screen, memory):  # noqa: F811
    ctx, reg, _, _ = screen
    ctx.vision = lambda png, q: "A browser showing a news site."
    model = ScriptedModel(
        [Reply("I'm sorry, I can't see your screen."), Reply("You're reading a news site.")]
    )
    agent = Agent(model, reg, memory)
    assert agent.ask("thoughts on this article?") == "You're reading a news site."
    assert all("can't see" not in str(m.get("content")) for m in agent.history)
    assert "news site" in model.calls[1][0][-1]["content"]


def test_no_extra_look_when_the_model_already_looked(screen, memory):  # noqa: F811
    ctx, reg, _, _ = screen
    looks = []
    ctx.vision = lambda png, q: looks.append(q) or "A black screen."
    model = ScriptedModel(
        [
            Reply("", [call("look_at_screen", question="?")]),
            Reply("I can't see much on your screen."),
        ]
    )
    agent = Agent(model, reg, memory)
    assert agent.ask("thoughts?") == "I can't see much on your screen."
    assert len(looks) == 1


def test_phone_without_screen_tools_answers_normally(make_ctx, memory, monkeypatch):  # noqa: F811
    from arize_assistant.tools import phone

    monkeypatch.setattr(phone, "available", lambda: False)
    model = ScriptedModel([Reply("I can't see your screen on the phone.")])
    agent = Agent(model, mobile_registry(make_ctx()), memory)
    assert agent.ask("what's on my screen?") == "I can't see your screen on the phone."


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
