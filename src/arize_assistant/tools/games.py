"""Find the user's installed games, their folders and save files, and launch them.

Reads each launcher's own records: Steam's library and app manifests, Epic's install
manifests, GOG's registry entries, and the standard folders of Xbox / Game Pass, Riot,
Ubisoft and EA.
"""

from __future__ import annotations

import json
import os
import re
import string
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .base import Tool, ToolContext, ToolError


@dataclass
class Game:
    name: str
    launcher: str
    folder: Path
    size_gb: float | None = None
    launch: str = ""  # a link that starts the game through its launcher


_KV = re.compile(r'"([^"]+)"\s+"((?:[^"\\]|\\.)*)"')


def _vdf(text: str, key: str) -> list[str]:
    """Values for ``key`` in Valve's simple key/value files (.vdf, .acf)."""
    return [v.replace("\\\\", "\\") for k, v in _KV.findall(text) if k.lower() == key]


def _drives() -> list[Path]:
    if sys.platform != "win32":
        return []
    return [Path(f"{d}:\\") for d in string.ascii_uppercase if Path(f"{d}:\\").exists()]


def _program_files() -> list[Path]:
    return [
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")),
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")),
    ]


# --- Steam ------------------------------------------------------------------------------


def steam_root() -> Path | None:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
                path = Path(winreg.QueryValueEx(key, "SteamPath")[0])
                if path.exists():
                    return path
        except OSError:
            pass
        candidates = [pf / "Steam" for pf in reversed(_program_files())]
    else:
        candidates = [Path.home() / ".steam/steam", Path.home() / ".local/share/Steam"]
    return next((c for c in candidates if c.exists()), None)


def steam_libraries(root: Path) -> list[Path]:
    libs = [root]
    vdf = root / "steamapps" / "libraryfolders.vdf"
    if vdf.exists():
        for p in _vdf(vdf.read_text(encoding="utf-8", errors="replace"), "path"):
            lib = Path(p)
            if lib.exists() and all(lib.resolve() != x.resolve() for x in libs):
                libs.append(lib)
    return libs


def steam_games(root: Path) -> list[Game]:
    games = []
    for lib in steam_libraries(root):
        for acf in sorted((lib / "steamapps").glob("appmanifest_*.acf")):
            text = acf.read_text(encoding="utf-8", errors="replace")

            def first(key: str, text: str = text) -> str:
                found = _vdf(text, key)
                return found[0] if found else ""

            name, folder, appid = first("name"), first("installdir"), first("appid")
            if not name or not folder or "Steamworks" in name:
                continue
            size = first("sizeondisk")
            games.append(
                Game(
                    name,
                    "Steam",
                    lib / "steamapps" / "common" / folder,
                    round(int(size) / 1e9, 1) if size.isdigit() else None,
                    f"steam://rungameid/{appid}" if appid else "",
                )
            )
    return games


# --- Epic, GOG and folder-based launchers ----------------------------------------------


def epic_manifests() -> Path:
    data = Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData"))
    return data / "Epic" / "EpicGamesLauncher" / "Data" / "Manifests"


def epic_games(manifests: Path) -> list[Game]:
    games = []
    if not manifests.is_dir():
        return games
    for item in sorted(manifests.glob("*.item")):
        try:
            data = json.loads(item.read_text(encoding="utf-8", errors="replace"))
        except ValueError:
            continue
        name, location = data.get("DisplayName"), data.get("InstallLocation")
        if not name or not location:
            continue
        app, size = data.get("AppName", ""), data.get("InstallSize")
        games.append(
            Game(
                name,
                "Epic",
                Path(location),
                round(size / 1e9, 1) if isinstance(size, (int, float)) else None,
                f"com.epicgames.launcher://apps/{app}?action=launch&silent=true" if app else "",
            )
        )
    return games


def gog_games() -> list[Game]:
    if sys.platform != "win32":
        return []
    import winreg

    games = []
    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\GOG.com\Games"
        ) as key:
            for i in range(winreg.QueryInfoKey(key)[0]):
                game_id = winreg.EnumKey(key, i)
                with winreg.OpenKey(key, game_id) as g:
                    try:
                        name = winreg.QueryValueEx(g, "gameName")[0]
                        path = winreg.QueryValueEx(g, "path")[0]
                    except OSError:
                        continue
                games.append(
                    Game(name, "GOG", Path(path), None, f"goggalaxy://openGameView/{game_id}")
                )
    except OSError:
        pass
    return games


def launcher_folders() -> list[tuple[str, Path]]:
    """Folders where a launcher puts one subfolder per game."""
    pf, pf86 = _program_files()
    found = [("Xbox", d / "XboxGames") for d in _drives()]
    found += [
        ("Riot", Path(r"C:\Riot Games")),
        ("Ubisoft", pf86 / "Ubisoft" / "Ubisoft Game Launcher" / "games"),
        ("EA", pf / "EA Games"),
        ("GOG", pf86 / "GOG Galaxy" / "Games"),
    ]
    return [(name, path) for name, path in found if path.is_dir()]


def folder_games(folders: list[tuple[str, Path]]) -> list[Game]:
    games = []
    for launcher, root in folders:
        for sub in sorted(p for p in root.iterdir() if p.is_dir()):
            games.append(Game(sub.name, launcher, sub))
    return games


def save_folders(home: Path | None = None, steam: Path | None = None) -> list[Path]:
    home = home or Path.home()
    candidates = [
        home / "Documents" / "My Games",
        home / "OneDrive" / "Documents" / "My Games",
        home / "Saved Games",
        home / "AppData" / "LocalLow",
    ]
    if steam:
        candidates.append(steam / "userdata")  # Steam cloud saves and settings
    return [c for c in candidates if c.is_dir()]


# --- everything together ---------------------------------------------------------------


def all_games() -> list[Game]:
    games: list[Game] = []
    root = steam_root()
    if root:
        games += steam_games(root)
    games += epic_games(epic_manifests())
    games += gog_games()
    games += folder_games(launcher_folders())
    seen, unique = set(), []
    for g in games:
        key = str(g.folder).lower()
        if key not in seen:
            seen.add(key)
            unique.append(g)
    return sorted(unique, key=lambda g: g.name.lower())


def game_folders() -> list[Path]:
    """The folders to let ARIZE use: game libraries and save-game folders."""
    folders: list[Path] = []
    root = steam_root()
    if root:
        folders += [lib / "steamapps" for lib in steam_libraries(root)]
    for g in epic_games(epic_manifests()) + gog_games():
        folders.append(g.folder.parent)
    folders += [path for _, path in launcher_folders()]
    folders += save_folders(steam=root)
    unique: list[Path] = []
    for f in folders:
        if f.is_dir() and all(f.resolve() != u.resolve() for u in unique):
            unique.append(f)
    return unique


# --- tools -------------------------------------------------------------------------------


def list_games(ctx: ToolContext, search: str = "") -> str:
    games = all_games()
    if search:
        games = [g for g in games if search.lower() in g.name.lower()]
    lines = []
    for g in games[:200]:
        size = f", {g.size_gb} GB" if g.size_gb else ""
        lines.append(f"- {g.name} ({g.launcher}{size}): {g.folder}")
    if not lines:
        lines.append("No installed games found" + (f" matching {search!r}" if search else "") + ".")
    saves = save_folders(steam=steam_root())
    if saves:
        lines.append("\nSave-game and settings folders:")
        lines += [f"- {s}" for s in saves]
    return "\n".join(lines)


def launch_game(ctx: ToolContext, name: str) -> str:
    matches = [g for g in all_games() if name.lower() in g.name.lower()]
    if not matches:
        raise ToolError(f"No installed game matches {name!r}. Use list_games to see them.")
    game = next((g for g in matches if g.name.lower() == name.lower()), matches[0])
    if not game.launch:
        raise ToolError(
            f"{game.name} ({game.launcher}) can't be started through its launcher by ARIZE. "
            f"Its files are in {game.folder}: find its .exe there and use start_program."
        )
    ctx.allow(f"Launch {game.name} ({game.launcher})")
    if sys.platform == "win32":
        os.startfile(game.launch)  # noqa: S606 - opens the launcher's own link
    else:
        subprocess.Popen(["xdg-open", game.launch])
    return f"Launching {game.name} through {game.launcher}."


TOOLS = [
    Tool(
        "list_games",
        "List the user's installed games (Steam, Epic, GOG, Xbox, Riot, Ubisoft, EA) with "
        "their folders and sizes, plus save-game folders.",
        {"search": {"type": "string", "description": "Part of a game's name (optional)"}},
        list_games,
    ),
    Tool(
        "launch_game",
        "Start an installed game through its launcher (Steam, Epic or GOG).",
        {"name": {"type": "string", "description": "The game's name, or part of it"}},
        launch_game,
        ["name"],
    ),
]
