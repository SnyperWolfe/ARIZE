"""Live view of the screen, and the real time in ARIZE's instructions."""

import json
import re
import threading
import time
from datetime import datetime

import httpx
import pytest
from PIL import Image
from test_arize import FakeDesktop, ScriptedModel, make_ctx, memory  # noqa: F401

from arize_assistant.agent import Agent
from arize_assistant.config import Config
from arize_assistant.live import LiveView
from arize_assistant.llm import Reply
from arize_assistant.tools import default_registry
from arize_assistant.tools import screen as screen_mod


class ScreenWithArize(FakeDesktop):
    """1920x1080 screen; ARIZE's window covers the right half and shows bright text."""

    def __init__(self):
        super().__init__()
        self.color = (30, 90, 160)
        self.grabs = 0

    def screenshot(self):
        self.grabs += 1
        img = Image.new("RGB", (1920, 1080), self.color)
        img.paste((255, 255, 255), (960, 0, 1920, 1080))  # ARIZE's window, bright
        return img

    def own_rects(self):
        return [(960, 0, 960, 1080)]


@pytest.fixture
def desk(monkeypatch):
    d = ScreenWithArize()
    monkeypatch.setattr(screen_mod, "_desktop", d)
    return d


def test_arize_window_is_blacked_out_not_hidden(desk):
    img = screen_mod.capture_masked()
    assert img.getpixel((100, 100)) == (30, 90, 160)  # the user's screen
    assert img.getpixel((1500, 900)) == (8, 10, 14)  # ARIZE's window, blacked out


def test_describes_only_when_the_screen_changes(desk):
    calls = []
    live = LiveView(lambda png, q: calls.append(q) or f"Description {len(calls)}", interval=5)
    live.describe_now()
    live.describe_now()  # nothing changed
    assert len(calls) == 1 and live.description == "Description 1"
    assert "blacked out" in calls[0] and "never guess" in calls[0]
    desk.color = (200, 40, 40)  # something new on screen
    live.describe_now()
    assert len(calls) == 2 and live.description == "Description 2"


def test_a_ticking_clock_does_not_count_as_a_change(desk, monkeypatch):
    calls = []
    live = LiveView(lambda png, q: calls.append(1) or "Desktop", interval=5)
    live.describe_now()
    base = desk.screenshot

    def with_clock():
        img = base()
        img.paste((255, 255, 255), (1800, 1040, 1860, 1070))  # the clock digits changed
        return img

    monkeypatch.setattr(desk, "screenshot", with_clock)
    live.describe_now()
    assert len(calls) == 1


def test_fresh_description_only_while_running_and_recent(desk):
    live = LiveView(lambda png, q: "A browser with YouTube open.", interval=5)
    live.describe_now()
    assert live.fresh_description() is None  # not running
    live._threads = [threading.Thread(target=lambda: time.sleep(0.5))]
    live._threads[0].start()
    assert live.fresh_description() == "A browser with YouTube open."
    live.described_at -= 100
    assert live.fresh_description() is None  # too old to trust


def test_background_loops_make_frames_and_pause_while_answering(desk):
    busy = threading.Lock()
    calls = []
    live = LiveView(lambda png, q: calls.append(1) or "Desktop.", interval=2, busy=busy)
    busy.acquire()  # ARIZE is answering
    live.start()
    try:
        deadline = time.monotonic() + 5
        while not live.frame and time.monotonic() < deadline:
            time.sleep(0.05)
        assert live.frame.startswith(b"\xff\xd8")  # a JPEG preview
        time.sleep(0.8)
        assert calls == []  # no describing while busy
        busy.release()
        deadline = time.monotonic() + 5
        while not calls and time.monotonic() < deadline:
            time.sleep(0.05)
        assert calls and live.state()["on"] is True
    finally:
        live.stop()
    assert live.state()["on"] is False


def test_agent_answers_from_the_live_view_without_a_new_screenshot(desk, make_ctx, memory):  # noqa: F811
    ctx = make_ctx()
    ctx.vision = lambda png, q: pytest.fail("should use the live description")
    model = ScriptedModel([Reply("You're watching a cooking video.")])
    agent = Agent(model, default_registry(ctx), memory)
    live = LiveView(lambda png, q: "YouTube in Chrome playing a cooking video.", interval=5)
    live.describe_now()
    live._threads = [threading.Thread(target=lambda: time.sleep(1))]
    live._threads[0].start()
    agent.live = live
    grabs = desk.grabs
    assert agent.ask("what's on my screen?") == "You're watching a cooking video."
    assert desk.grabs == grabs  # answered instantly from the live view
    tool_msg = model.calls[0][0][-1]
    assert (
        "Live view of the screen" in tool_msg["content"] and "cooking video" in tool_msg["content"]
    )
    assert "Live view is ON" in model.calls[0][0][0]["content"]


def test_prompt_has_the_exact_local_time(make_ctx, memory):  # noqa: F811
    agent = Agent(ScriptedModel([]), default_registry(make_ctx()), memory)
    prompt = agent.system_prompt("what time is it?")
    clock = datetime.now().strftime("%I:%M %p").lstrip("0")
    assert f"Right now it is {clock}" in prompt or re.search(
        r"Right now it is \d{1,2}:\d\d [AP]M", prompt
    )
    assert "never a clock read off the screen" in prompt


def test_live_endpoints(monkeypatch, tmp_path, desk):
    from arize_assistant.server import ArizeApp, make_server

    monkeypatch.setenv("ARIZE_HOME", str(tmp_path))
    app = ArizeApp(Config.load(), model=ScriptedModel([]))
    app.live.vision = lambda png, q: "Notepad with a shopping list."
    server = make_server(app, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    c = httpx.Client(
        base_url=f"http://127.0.0.1:{server.server_address[1]}",
        headers={"X-Arize-Token": app.token}, timeout=10,
    )  # fmt: skip
    try:
        assert c.get("/api/live").json()["on"] is False
        assert c.get("/api/live/frame").status_code == 204  # nothing yet
        assert c.post("/api/live", json={"on": True}).json()["on"] is True
        assert "live_view = true" in (tmp_path / "config.toml").read_text()
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            state = c.get("/api/live").json()
            if state["description"] and c.get("/api/live/frame").status_code == 200:
                break
            time.sleep(0.1)
        assert state["description"] == "Notepad with a shopping list."
        frame = c.get("/api/live/frame")
        assert frame.headers["content-type"] == "image/jpeg" and frame.content[:2] == b"\xff\xd8"
        r = c.post("/api/settings", json={"live_interval": 10}).json()
        assert r["ok"] and app.live.interval == 10
        assert c.post("/api/settings", json={"live_interval": 1}).json()["errors"]
        assert c.post("/api/live", json={"on": False}).json()["on"] is False
        assert "live_view = false" in (tmp_path / "config.toml").read_text()
    finally:
        app.live.stop()
        server.shutdown()


def test_live_view_resumes_after_restart(monkeypatch, tmp_path, desk):
    from arize_assistant.server import ArizeApp

    monkeypatch.setenv("ARIZE_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text("live_view = true\nlive_interval = 7\n")
    app = ArizeApp(Config.load(), model=ScriptedModel([]))
    try:
        assert app.live.running and app.live.interval == 7
    finally:
        app.live.stop()


def test_phone_has_no_live_view(monkeypatch, tmp_path):
    from arize_assistant.server import ArizeApp
    from arize_assistant.tools import phone

    monkeypatch.setenv("ARIZE_HOME", str(tmp_path))
    monkeypatch.setattr(phone, "available", lambda: False)
    app = ArizeApp(Config.load(), model=ScriptedModel([]), mobile=True)
    assert app.live is None and app.agent.live is None
    assert json.loads(json.dumps(app.settings()))["mobile"] is True
