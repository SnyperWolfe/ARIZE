"""Live view: ARIZE keeps watching the screen.

Two background loops:
- frames: about once a second, a small JPEG of the screen for the preview in the app;
- descriptions: every few seconds, if the screen changed, the vision model describes it,
  so questions about the screen get an instant, up-to-date answer.

A local vision model takes seconds per look, so "live" means a fresh description every
few seconds, not video. Describing pauses while ARIZE is answering, to leave the
graphics card to the chat model. ARIZE's own window is blacked out in every frame.
"""

from __future__ import annotations

import io
import logging
import threading
import time
from collections.abc import Callable

from .tools import ToolError, screen

log = logging.getLogger("arize")

LIVE_PROMPT = """\
This is a live screenshot of the user's computer screen (ARIZE's own window, if visible, \
is blacked out: ignore it). Describe concretely what is on screen right now: which \
programs or windows are open and in front, their titles, and the main content (readable \
text, game scenes, videos, errors). Keep it under 120 words.

{honesty}"""

FRAME_SECONDS = 1.0
PREVIEW_WIDTH = 960
# Average brightness difference (0-255, on a 64x36 thumbnail) that counts as a change: a new
# window over a tenth of the screen is about 5; a ticking clock or blinking cursor well under 1.
CHANGE_THRESHOLD = 1.5


class LiveView:
    def __init__(
        self,
        vision: Callable[[bytes, str], str] | None,
        interval: float = 5.0,
        busy: threading.Lock | None = None,
    ):
        self.vision = vision
        self.interval = interval
        self.busy = busy
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self.frame: bytes = b""  # latest preview JPEG
        self.frame_time = 0.0
        self.description = ""
        self.described_at = 0.0
        self.error = ""
        self._last_thumb = None

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._threads = [
            threading.Thread(target=self._frames, name="live-frames", daemon=True),
            threading.Thread(target=self._describe_loop, name="live-describe", daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=3)
        self._threads = []

    def state(self) -> dict:
        now = time.monotonic()
        return {
            "on": self.running,
            "interval": self.interval,
            "description": self.description,
            "age": round(now - self.described_at, 1) if self.described_at else None,
            "error": self.error,
        }

    def fresh_description(self, max_age: float | None = None) -> str | None:
        """The latest description if it's recent enough to answer from, else None."""
        max_age = max_age if max_age is not None else max(15.0, 3 * self.interval)
        if not (self.running and self.description and self.described_at):
            return None
        age = time.monotonic() - self.described_at
        return self.description if age <= max_age else None

    # --- background loops ----------------------------------------------------------

    def _grab(self):
        return screen.capture_masked()

    def _frames(self) -> None:
        while not self._stop.is_set():
            try:
                img = self._grab()
                small = img.copy()
                small.thumbnail((PREVIEW_WIDTH, PREVIEW_WIDTH))
                buf = io.BytesIO()
                small.save(buf, format="JPEG", quality=70)
                with self._lock:
                    self.frame, self.frame_time = buf.getvalue(), time.monotonic()
            except ToolError as exc:
                self.error = str(exc)
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                self.error = f"{type(exc).__name__}: {exc}"
            self._stop.wait(FRAME_SECONDS)

    @staticmethod
    def _thumb(img):
        return img.convert("L").resize((64, 36))

    def _changed(self, thumb) -> bool:
        """Compared with the screen as it was at the last description."""
        from PIL import ImageChops, ImageStat

        if self._last_thumb is None:
            return True
        diff = ImageStat.Stat(ImageChops.difference(self._last_thumb, thumb)).mean[0]
        return diff >= CHANGE_THRESHOLD

    def _describe_loop(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            if self.busy is not None and self.busy.locked():
                self._stop.wait(0.5)  # ARIZE is answering: leave the graphics card to it
                continue
            try:
                self.describe_now()
            except Exception as exc:  # noqa: BLE001
                self.error = f"{type(exc).__name__}: {exc}"
                log.warning("Live view: %s", self.error)
            spent = time.monotonic() - started
            self._stop.wait(max(0.5, self.interval - spent))

    def describe_now(self, force: bool = False) -> None:
        if self.vision is None:
            self.error = "No vision model is set up."
            return
        img = self._grab()
        thumb = self._thumb(img)
        stale = time.monotonic() - self.described_at > 60
        if not (force or self._changed(thumb) or not self.description or stale):
            self.described_at = time.monotonic()  # nothing changed: still up to date
            return
        png = io.BytesIO()
        screen._shrink(img).save(png, format="PNG", optimize=True)
        answer = self.vision(png.getvalue(), LIVE_PROMPT.format(honesty=screen.HONESTY))
        answer = (answer or "").strip()
        if answer:
            self.description, self.described_at, self.error = answer, time.monotonic(), ""
            self._last_thumb = thumb
