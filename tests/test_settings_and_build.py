"""Settings panel, personality, unlimited steps, and the building tools."""

import json
import sys
import time

import httpx
import pytest
from test_arize import (  # noqa: F401 - fixtures are found by name
    ScriptedModel,
    app_server,
    call,
    make_ctx,
    memory,
)

from arize_assistant import cli
from arize_assistant.agent import UNLIMITED_STEPS, UNRESTRICTED_STEPS, Agent
from arize_assistant.config import Config, save_setting
from arize_assistant.llm import Reply
from arize_assistant.tools import default_registry, mobile_registry

# --- settings -------------------------------------------------------------------------


def test_save_setting_keeps_multiline_text_valid(tmp_path):
    path = tmp_path / "config.toml"
    text = 'Line one\nSay "hi" and use C:\\Users\\me\n  indented ✓'
    save_setting("personality", text, path)
    save_setting("user_name", "Sam", path)
    cfg = Config.load(path)
    assert cfg.personality == text and cfg.user_name == "Sam"


def test_settings_api_reads_and_applies_everything(app_server, tmp_path):  # noqa: F811
    app, _, client, _ = app_server
    s = client.get("/api/settings").json()
    assert s["ai"]["model"] and s["ai"]["max_steps"] == 30 and s["ui"] == {}

    godot = tmp_path / "Godot.exe"
    godot.write_text("")
    changes = {
        "model": "qwen3:14b",
        "vision_model": "qwen3-vl:8b",
        "think": True,
        "context_length": 32768,
        "max_steps": 0,
        "workspace": str(tmp_path),
        "godot_path": str(godot),
        "control_minutes": 25,
        "user_name": "Sam",
        "personality": "Talk like a pirate.\nKeep it short.",
        "ui": {"color": "#9b7bff", "core": "hex"},
    }
    r = client.post("/api/settings", json=changes).json()
    assert r["ok"] and r["errors"] == {}
    agent, ctx = app.agent, app.agent.tools.ctx
    assert agent.model.model == "qwen3:14b" and agent.think is True
    assert agent.max_steps == UNLIMITED_STEPS
    assert ctx.workspace == tmp_path.resolve() and ctx.godot_path == str(godot)
    assert ctx.control_minutes == 25
    prompt = agent.system_prompt("hi")
    assert "The user's name is Sam." in prompt and "Talk like a pirate." in prompt

    # Saved: a fresh load of the settings file and the look file gives the same values.
    cfg = Config.load(app.cfg.home / "config.toml")
    assert (cfg.model, cfg.vision_model, cfg.think, cfg.context_length) == (
        "qwen3:14b", "qwen3-vl:8b", True, 32768,
    )  # fmt: skip
    assert (cfg.max_steps, cfg.user_name, cfg.personality) == (0, "Sam", changes["personality"])
    assert client.get("/api/settings").json()["ui"] == {"color": "#9b7bff", "core": "hex"}
    client.post("/api/settings", json={"ui": {"bg": "nebula"}})
    assert client.get("/api/settings").json()["ui"]["core"] == "hex"  # merged, not replaced


def test_settings_api_refuses_bad_values(app_server):  # noqa: F811
    app, _, client, _ = app_server
    r = client.post(
        "/api/settings",
        json={
            "workspace": "/no/such/folder",
            "godot_path": "/no/such/godot",
            "model": "bad name; rm -rf",
            "context_length": 10,
            "max_steps": -5,
            "user_name": "x" * 100,
            "mystery": 1,
            "think": True,
        },
    ).json()
    assert not r["ok"]
    assert set(r["errors"]) == {
        "workspace", "godot_path", "model", "context_length", "max_steps", "user_name",
        "mystery",
    }  # fmt: skip
    assert app.agent.think is True  # the good one still applied


def test_unlimited_steps_and_unrestricted_together(make_ctx, memory):  # noqa: F811
    agent = Agent(ScriptedModel([]), default_registry(make_ctx()), memory, max_steps=0)
    assert agent.max_steps == UNLIMITED_STEPS
    agent.set_unrestricted(True)
    assert agent.max_steps == UNLIMITED_STEPS
    agent.set_max_steps(30)
    assert agent.max_steps == UNRESTRICTED_STEPS
    agent.set_unrestricted(False)
    assert agent.max_steps == 30


def test_cli_agent_gets_name_and_personality(tmp_path, monkeypatch):
    monkeypatch.setenv("ARIZE_HOME", str(tmp_path))
    save_setting("user_name", "Sam", tmp_path / "config.toml")
    save_setting("personality", "Be brief.", tmp_path / "config.toml")
    prompt = cli.build_agent(Config.load()).system_prompt("hi")
    assert "Sam" in prompt and "Be brief." in prompt


def test_building_section_only_on_desktop(make_ctx, memory, monkeypatch):  # noqa: F811
    from arize_assistant.tools import phone

    monkeypatch.setattr(phone, "available", lambda: False)
    desktop = Agent(ScriptedModel([]), default_registry(make_ctx()), memory)
    mobile = Agent(ScriptedModel([]), mobile_registry(make_ctx()), memory)
    assert "Building software" in desktop.system_prompt("hi")
    assert "Building software" not in mobile.system_prompt("hi")
    assert "start_program" not in mobile.tools.tools and "edit_file" in mobile.tools.tools


# --- building tools ---------------------------------------------------------------------


def run(reg, tool, **args):
    return reg.call(tool, json.dumps(args))


def test_edit_file(make_ctx, tmp_path):  # noqa: F811
    reg = default_registry(make_ctx())
    (tmp_path / "app.py").write_text("x = 1\ny = 2\nx = 1\n")
    assert "appears 2 times" in run(
        reg, "edit_file", path="app.py", old_text="x = 1", new_text="x = 5"
    )
    assert "wasn't found" in run(reg, "edit_file", path="app.py", old_text="z", new_text="q")
    assert "replaced 1 place" in run(
        reg, "edit_file", path="app.py", old_text="y = 2", new_text="y = 3"
    )
    assert "replaced 2 places" in run(
        reg, "edit_file", path="app.py", old_text="x = 1", new_text="x = 5", replace_all=True
    )
    assert (tmp_path / "app.py").read_text() == "x = 5\ny = 3\nx = 5\n"
    assert "not a file" in run(reg, "edit_file", path="nope.py", old_text="a", new_text="b")


def test_edit_file_asks_permission(make_ctx, tmp_path):  # noqa: F811
    ctx = make_ctx(answer=False)
    (tmp_path / "a.txt").write_text("hello")
    out = run(default_registry(ctx), "edit_file", path="a.txt", old_text="hello", new_text="bye")
    assert "declined" in out and (tmp_path / "a.txt").read_text() == "hello"


def test_run_command_in_a_folder(make_ctx, tmp_path):  # noqa: F811
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / "marker.txt").write_text("")
    reg = default_registry(make_ctx())
    out = run(reg, "run_command", command="ls", folder="proj")
    assert "marker.txt" in out
    assert "not a folder" in run(reg, "run_command", command="ls", folder="missing")


def test_start_and_stop_program(make_ctx, tmp_path):  # noqa: F811
    reg = default_registry(make_ctx())
    script = tmp_path / "server.py"
    script.write_text(
        "import time\nprint('Serving on http://127.0.0.1:5000', flush=True)\n"
        "while True:\n    time.sleep(0.2)\n"
    )
    t = time.monotonic()
    out = run(reg, "start_program", command=f'"{sys.executable}" server.py')
    assert time.monotonic() - t < 10  # didn't wait for it to finish
    assert "It's running." in out and "Serving on http://127.0.0.1:5000" in out
    pid = int(out.split("(id ")[1].split(")")[0])
    stopped = run(reg, "stop_program", program_id=pid)
    assert f"Stopped program {pid}" in stopped
    assert "No program" in run(reg, "stop_program", program_id=pid)

    out = run(reg, "start_program", command=f'"{sys.executable}" -c "raise SystemExit(3)"')
    assert "already stopped, with exit code 3" in out


def test_download_file(make_ctx, tmp_path, monkeypatch):  # noqa: F811
    from arize_assistant.tools import files

    def fake_stream(method, url, **kw):
        req = httpx.Request(method, url)
        if "missing" in url:
            return httpx.Client().stream("GET", url)  # never reached in this test
        return _Resp(httpx.Response(200, content=b"PNGDATA" * 100, request=req))

    class _Resp:
        def __init__(self, resp):
            self.resp = resp

        def __enter__(self):
            return self.resp

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(files.httpx, "stream", fake_stream)
    reg = default_registry(make_ctx())
    out = run(reg, "download_file", url="https://example.com/a.png", path="assets/a.png")
    assert "Downloaded" in out and (tmp_path / "assets" / "a.png").read_bytes() == b"PNGDATA" * 100
    assert "Only http" in run(reg, "download_file", url="file:///etc/passwd", path="x")


def test_agent_builds_with_tools(make_ctx, memory, tmp_path):  # noqa: F811
    """A scripted 'build a website' run: write, edit, then answer."""
    model = ScriptedModel(
        [
            Reply("", [call("write_file", path="site/index.html", content="<h1>Hi</h1>")]),
            Reply("", [call("edit_file", path="site/index.html", old_text="Hi", new_text="Hello")]),
            Reply("Done: open site/index.html."),
        ]
    )
    agent = Agent(model, default_registry(make_ctx(confirm_actions=False)), memory)
    assert agent.ask("build me a page") == "Done: open site/index.html."
    assert (tmp_path / "site" / "index.html").read_text() == "<h1>Hello</h1>"


@pytest.mark.parametrize("steps", [0, 5])
def test_settings_steps_survive_restart(tmp_path, monkeypatch, steps):
    monkeypatch.setenv("ARIZE_HOME", str(tmp_path))
    save_setting("max_steps", steps, tmp_path / "config.toml")
    agent = cli.build_agent(Config.load())
    assert agent.max_steps == (UNLIMITED_STEPS if steps == 0 else steps)
