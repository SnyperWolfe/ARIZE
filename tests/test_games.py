"""Finding games and save folders, launching games, and extra allowed folders."""

import json

import pytest
from test_arize import (  # noqa: F401 - fixtures are found by name
    ScriptedModel,
    app_server,
    make_ctx,
    memory,
)

from arize_assistant.agent import Agent
from arize_assistant.config import Config, save_setting
from arize_assistant.tools import default_registry, games, mobile_registry


def _acf(appid, name, installdir, size):
    return (
        '"AppState"\n{\n'
        f'\t"appid"\t\t"{appid}"\n\t"name"\t\t"{name}"\n'
        f'\t"installdir"\t\t"{installdir}"\n\t"SizeOnDisk"\t\t"{size}"\n}}\n'
    )


@pytest.fixture
def fake_pc(tmp_path, monkeypatch):
    """A Steam install with two libraries, an Epic game, a Riot folder and save folders."""
    steam = tmp_path / "Steam"
    lib2 = tmp_path / "D" / "SteamLibrary"
    for lib in (steam, lib2):
        (lib / "steamapps" / "common").mkdir(parents=True)
    (steam / "steamapps" / "libraryfolders.vdf").write_text(
        '"libraryfolders"\n{\n\t"0"\n\t{\n\t\t"path"\t\t"' + str(steam) + '"\n\t}\n'
        '\t"1"\n\t{\n\t\t"path"\t\t"' + str(lib2) + '"\n\t}\n}\n'
    )
    (steam / "steamapps" / "appmanifest_413150.acf").write_text(
        _acf(413150, "Stardew Valley", "Stardew Valley", 650_000_000)
    )
    (lib2 / "steamapps" / "appmanifest_1091500.acf").write_text(
        _acf(1091500, "Cyberpunk 2077", "Cyberpunk 2077", 70_000_000_000)
    )
    (steam / "steamapps" / "appmanifest_228980.acf").write_text(
        _acf(228980, "Steamworks Common Redistributables", "Steamworks Shared", 0)
    )
    (steam / "userdata").mkdir()

    epic = tmp_path / "Manifests"
    epic.mkdir()
    fortnite = tmp_path / "Epic Games" / "Fortnite"
    fortnite.mkdir(parents=True)
    (epic / "abc.item").write_text(
        json.dumps(
            {
                "DisplayName": "Fortnite",
                "InstallLocation": str(fortnite),
                "AppName": "Fortnite",
                "InstallSize": 30_000_000_000,
            }
        )  # fmt: skip
    )
    (epic / "broken.item").write_text("{not json")

    riot = tmp_path / "Riot Games"
    (riot / "VALORANT").mkdir(parents=True)

    home = tmp_path / "home"
    (home / "Documents" / "My Games").mkdir(parents=True)
    (home / "Saved Games").mkdir()

    monkeypatch.setattr(games, "steam_root", lambda: steam)
    monkeypatch.setattr(games, "epic_manifests", lambda: epic)
    monkeypatch.setattr(games, "gog_games", lambda: [])
    monkeypatch.setattr(games, "launcher_folders", lambda: [("Riot", riot)])
    real_saves = games.save_folders
    monkeypatch.setattr(
        games, "save_folders", lambda home_=None, steam=None: real_saves(home, steam)
    )
    return {"steam": steam, "lib2": lib2, "fortnite": fortnite, "riot": riot, "home": home}


def test_finds_games_from_every_launcher(fake_pc):
    found = {g.name: g for g in games.all_games()}
    assert set(found) == {"Stardew Valley", "Cyberpunk 2077", "Fortnite", "VALORANT"}
    cp = found["Cyberpunk 2077"]
    assert cp.launcher == "Steam" and cp.size_gb == 70.0
    assert cp.folder == fake_pc["lib2"] / "steamapps" / "common" / "Cyberpunk 2077"
    assert cp.launch == "steam://rungameid/1091500"
    assert found["Fortnite"].launch.startswith("com.epicgames.launcher://apps/Fortnite")
    assert found["VALORANT"].launcher == "Riot" and found["VALORANT"].launch == ""


def test_vdf_paths_with_windows_backslashes():
    text = '"path"\t\t"D:\\\\SteamLibrary"\n"name"\t"A \\"quoted\\" name"'
    assert games._vdf(text, "path") == ["D:\\SteamLibrary"]


def test_game_folders_cover_libraries_and_saves(fake_pc):
    folders = {str(f) for f in games.game_folders()}
    assert str(fake_pc["steam"] / "steamapps") in folders
    assert str(fake_pc["lib2"] / "steamapps") in folders
    assert str(fake_pc["fortnite"].parent) in folders
    assert str(fake_pc["riot"]) in folders
    assert str(fake_pc["home"] / "Documents" / "My Games") in folders
    assert str(fake_pc["steam"] / "userdata") in folders


def test_list_games_tool(fake_pc, make_ctx):  # noqa: F811
    reg = default_registry(make_ctx())
    out = reg.call("list_games", "{}")
    assert "- Cyberpunk 2077 (Steam, 70.0 GB):" in out and "Fortnite (Epic" in out
    assert "Save-game and settings folders:" in out and "My Games" in out
    only = reg.call("list_games", json.dumps({"search": "stardew"}))
    assert "Stardew Valley" in only and "Cyberpunk" not in only
    assert "No installed games found matching 'zelda'" in reg.call(
        "list_games", json.dumps({"search": "zelda"})
    )


def test_launch_game(fake_pc, make_ctx, monkeypatch):  # noqa: F811
    opened = []
    monkeypatch.setattr(games.subprocess, "Popen", lambda cmd: opened.append(cmd))
    monkeypatch.setattr(games.sys, "platform", "linux")
    ctx = make_ctx()
    reg = default_registry(ctx)
    assert "Launching Cyberpunk 2077" in reg.call("launch_game", json.dumps({"name": "cyberpunk"}))
    assert opened == [["xdg-open", "steam://rungameid/1091500"]]
    assert "Launch Cyberpunk 2077" in ctx.asked[0]
    assert "can't be started" in reg.call("launch_game", json.dumps({"name": "valorant"}))
    assert "No installed game" in reg.call("launch_game", json.dumps({"name": "zelda"}))

    denied = make_ctx(answer=False)
    out = default_registry(denied).call("launch_game", json.dumps({"name": "stardew"}))
    assert "declined" in out and len(opened) == 1


def test_extra_folders_are_usable(make_ctx, tmp_path):  # noqa: F811
    ctx = make_ctx()
    games_dir = tmp_path.parent / f"games-{tmp_path.name}"
    games_dir.mkdir()
    (games_dir / "save.dat").write_text("level 7")
    reg = default_registry(ctx)
    assert "Settings > Powers" in reg.call(
        "read_file", json.dumps({"path": str(games_dir / "save.dat")})
    )
    ctx.extra_folders = [games_dir.resolve()]
    assert reg.call("read_file", json.dumps({"path": str(games_dir / "save.dat")})) == "level 7"


def test_extra_folders_setting(app_server, tmp_path):  # noqa: F811
    app, _, client, _ = app_server
    a, b = tmp_path / "SteamLibrary", tmp_path / "My Games"
    a.mkdir()
    b.mkdir()
    r = client.post("/api/settings", json={"extra_folders": [str(a), str(b)]}).json()
    assert r["ok"] and r["settings"]["ai"]["extra_folders"] == [str(a), str(b)]
    assert app.agent.tools.ctx.extra_folders == [a.resolve(), b.resolve()]
    assert Config.load(app.cfg.home / "config.toml").extra_folders == [str(a), str(b)]

    r = client.post("/api/settings", json={"extra_folders": [str(a), "/no/such/dir"]}).json()
    assert not r["ok"] and "/no/such/dir" in r["errors"]["extra_folders"]
    assert app.agent.tools.ctx.extra_folders == [a.resolve(), b.resolve()]  # unchanged


def test_find_game_folders_endpoint(app_server, fake_pc):  # noqa: F811
    _, _, client, _ = app_server
    found = client.post("/api/games/folders").json()["folders"]
    assert str(fake_pc["lib2"] / "steamapps") in found


def test_extra_folders_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("ARIZE_HOME", str(tmp_path))
    monkeypatch.setenv("ARIZE_EXTRA_FOLDERS", r"D:\Games; E:\SteamLibrary")
    assert Config.load().extra_folders == [r"D:\Games", r"E:\SteamLibrary"]


def test_extra_folders_survive_a_restart(tmp_path, monkeypatch):
    from arize_assistant import cli

    monkeypatch.setenv("ARIZE_HOME", str(tmp_path))
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    save_setting("extra_folders", [str(games_dir)], tmp_path / "config.toml")
    agent = cli.build_agent(Config.load())
    assert agent.tools.ctx.extra_folders == [games_dir.resolve()]


def test_games_section_only_on_desktop(make_ctx, memory, monkeypatch):  # noqa: F811
    from arize_assistant.tools import phone

    monkeypatch.setattr(phone, "available", lambda: False)
    desktop = Agent(ScriptedModel([]), default_registry(make_ctx()), memory)
    mobile = Agent(ScriptedModel([]), mobile_registry(make_ctx()), memory)
    assert "anti-cheat" in desktop.system_prompt("hi") and "backup" in desktop.system_prompt("hi")
    assert "list_games" not in mobile.tools.tools
