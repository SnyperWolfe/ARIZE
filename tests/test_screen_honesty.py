"""ARIZE hides her own window for screenshots, and rulers only appear for clicking."""

import io
import json

from PIL import Image
from test_arize import FakeDesktop, make_ctx, memory, screen  # noqa: F401

from arize_assistant.tools import default_registry
from arize_assistant.tools import screen as screen_mod


class WindowedDesktop(FakeDesktop):
    """A fake desktop whose screenshot shows the ARIZE window unless it's minimized."""

    def __init__(self):
        super().__init__()
        self.arize_visible = True
        self.shots = []

    def hide_self(self):
        if not self.arize_visible:
            return []
        self.arize_visible = False
        return ["arize-window"]

    def restore(self, windows):
        if windows:
            self.arize_visible = True

    def screenshot(self):
        self.shots.append(self.arize_visible)
        # Red where ARIZE's window would be, black otherwise.
        return Image.new("RGB", (1920, 1080), (200, 0, 0) if self.arize_visible else (0, 0, 0))


def _magenta_pixels(png: bytes) -> int:
    img = Image.open(io.BytesIO(png)).convert("RGB").crop((0, 0, 200, 12))
    pixels = img.load()
    return sum(
        1 for x in range(img.width) for y in range(img.height) if pixels[x, y] == (255, 0, 255)
    )


def test_plain_look_hides_arize_then_brings_it_back(make_ctx, monkeypatch):  # noqa: F811
    desk = WindowedDesktop()
    monkeypatch.setattr(screen_mod, "_desktop", desk)
    images = []
    ctx = make_ctx()
    ctx.vision = lambda png, q: images.append(png) or "An empty desktop."
    out = default_registry(ctx).call("look_at_screen", json.dumps({"question": "what's here?"}))
    assert out.endswith("An empty desktop.")
    assert desk.shots == [False]  # ARIZE wasn't in the screenshot
    assert desk.arize_visible  # and came straight back
    assert _magenta_pixels(images[0]) == 0  # no rulers for a plain look


def test_look_before_clicking_keeps_arize_out_of_the_way(make_ctx, monkeypatch):  # noqa: F811
    desk = WindowedDesktop()
    monkeypatch.setattr(screen_mod, "_desktop", desk)
    images = []
    ctx = make_ctx()
    ctx.vision = lambda png, q: images.append(png) or "Play at (500, 620)."
    reg = default_registry(ctx)
    reg.call("look_at_screen", json.dumps({"question": "where's Play?", "positions": True}))
    assert desk.shots == [False] and not desk.arize_visible  # stays hidden while clicking
    assert _magenta_pixels(images[0]) > 0  # rulers for positions
    screen_mod.restore_self()  # the server does this when the answer is finished
    assert desk.arize_visible


def test_server_brings_arize_back_after_answering(monkeypatch, tmp_path):
    import threading

    import httpx
    from test_arize import ScriptedModel, call

    from arize_assistant.config import Config
    from arize_assistant.llm import Reply
    from arize_assistant.server import ArizeApp, make_server

    monkeypatch.setenv("ARIZE_HOME", str(tmp_path))
    desk = WindowedDesktop()
    monkeypatch.setattr(screen_mod, "_desktop", desk)
    model = ScriptedModel(
        [Reply("", [call("look_at_screen", question="find Play", positions=True)]), Reply("Done.")]
    )
    app = ArizeApp(Config.load(), model=model)
    app.agent.tools.ctx.vision = lambda png, q: "Play at (500, 620)."
    server = make_server(app, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        text = httpx.post(
            base + "/api/chat", json={"message": "press play"},
            headers={"X-Arize-Token": app.token}, timeout=10,
        ).text  # fmt: skip
        assert '"done"' in text
        assert desk.shots == [False] and desk.arize_visible
    finally:
        server.shutdown()
