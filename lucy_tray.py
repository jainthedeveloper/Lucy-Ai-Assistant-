"""LUCY as a system tray app -- no terminal window, hotkey works anywhere in Windows.

Run with pythonw.exe (or the Start LUCY shortcut) and she sits by the clock. Hold the
push-to-talk key from any application, speak, release. The tray icon colour shows what
she is doing.

Two things change versus the console version, both consequences of having no terminal:

1. Confirmations use a native Windows dialog, not `input()`. The permission gate's
   typed fallback reads from stdin, which does not exist here -- without a replacement
   every HIGH-risk action would hang forever waiting on a prompt nobody can see. The
   dialog is deliberately blocking and topmost: a confirmation you can miss is not a
   confirmation.

2. Everything is written to the audit log rather than printed, since there is nowhere
   to print. Errors additionally raise a tray balloon so failures are not silent.
"""

from __future__ import annotations

import ctypes
import os
import queue
import subprocess
import threading
import traceback
from pathlib import Path

from PIL import Image, ImageDraw

import pystray

import lucy
from llm.client import build_client
from permission_gate import GateConfig, PermissionGate
from tools.browser import BrowserTools
from voice.stt import PushToTalkSTT, parse_yes_no
from voice.tts import TTS

# Win32 MessageBox constants.
MB_YESNO = 0x04
MB_OK = 0x00
MB_ICONWARNING = 0x30
MB_ICONINFORMATION = 0x40
MB_SETFOREGROUND = 0x10000
MB_TOPMOST = 0x40000
IDYES = 6

ERROR_ALREADY_EXISTS = 183
SINGLETON_NAME = "Global\\LucyVoiceAssistantSingleton"


def already_running() -> bool:
    """True if another LUCY is already up.

    Without this guard, double-clicking the shortcut twice starts a second instance
    that then fails deep inside Playwright, because Chrome refuses to open a profile
    directory another Chrome already holds. That surfaces as a 200-line browser log
    about `exitCode=21` which says nothing about the actual cause. A named mutex is
    the cheap, atomic way to catch it up front -- Windows releases it automatically
    when the process dies, so a crashed LUCY never leaves a stale lock behind."""
    kernel32 = ctypes.windll.kernel32
    kernel32.CreateMutexW(None, False, SINGLETON_NAME)
    return kernel32.GetLastError() == ERROR_ALREADY_EXISTS


def info_box(message: str, title: str = "LUCY") -> None:
    ctypes.windll.user32.MessageBoxW(
        None, message, title, MB_OK | MB_ICONINFORMATION | MB_SETFOREGROUND | MB_TOPMOST
    )

STATE_COLORS = {
    "idle": (110, 118, 129),      # grey  -- waiting for the hotkey
    "listening": (220, 70, 70),   # red   -- recording your voice
    "thinking": (230, 170, 40),   # amber -- LLM / browsing
    "speaking": (70, 180, 110),   # green -- talking back
    "error": (200, 60, 160),      # pink  -- something failed, check the log
}


def make_icon_image(color) -> Image.Image:
    """A filled circle in the state colour, with a hole -- reads clearly at 16px in the
    tray against both light and dark taskbars."""
    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([4, 4, size - 4, size - 4], fill=color)
    d.ellipse([22, 22, size - 22, size - 22], fill=(0, 0, 0, 0))
    return img


def windows_confirm(prompt: str) -> bool:
    """Blocking, always-on-top yes/no dialog. Used as the permission gate's typed
    confirmation fallback when voice confirmation was ambiguous or unavailable."""
    result = ctypes.windll.user32.MessageBoxW(
        None,
        prompt + "\n\nAllow this?",
        "LUCY needs your permission",
        MB_YESNO | MB_ICONWARNING | MB_SETFOREGROUND | MB_TOPMOST,
    )
    return result == IDYES


class LucyTray:
    def __init__(self, config_path: str = "config.yaml"):
        self.config = lucy.load_config(config_path)
        self.log_path = lucy.log_path_for_today(self.config)
        self.stop_event = threading.Event()
        self.icon = None
        self._state = "idle"
        self._status_text = "Starting..."
        self._errors: queue.Queue = queue.Queue()

        voice_cfg = self.config.get("voice") or {}
        self.stt_cfg = voice_cfg.get("stt", {})
        self.tts_cfg = voice_cfg.get("tts", {})
        self.hotkey = self.stt_cfg.get("hotkey", "f9")

    # -- lifecycle ----------------------------------------------------------

    def build(self):
        self.llm = build_client(self.config.get("llm", {}))

        self.tts = TTS(
            voice=self.tts_cfg.get("voice", "en-US-EmmaMultilingualNeural"),
            rate=self.tts_cfg.get("rate", "-4%"),
        )
        self.tts.warmup()

        self.stt = PushToTalkSTT(
            provider=self.stt_cfg.get("provider", "auto"),
            model_size=self.stt_cfg.get("model_size", "base.en"),
            device=self.stt_cfg.get("device", "cpu"),
            compute_type=self.stt_cfg.get("compute_type", "int8"),
            groq_model=self.stt_cfg.get("groq_model", "whisper-large-v3-turbo"),
            input_device=self.stt_cfg.get("input_device"),
        )

        self.gate = PermissionGate(
            config=GateConfig.from_dict(self.config.get("permission_gate") or {}),
            voice_confirm_fn=self._voice_confirm,
            typed_confirm_fn=windows_confirm,
            log_path=self.log_path,
        )

        browser_cfg = self.config.get("browser") or {}
        profile_dir = Path(browser_cfg.get("chrome_profile_dir", "./chrome-profile-lucy"))
        try:
            self.browser = BrowserTools(
                gate=self.gate,
                profile_dir=profile_dir,
                headless=bool(browser_cfg.get("headless", True)),
                search_provider=(self.config.get("search") or {}).get("provider", "auto"),
            )
        except Exception as exc:
            # Playwright reports a locked profile as a generic "target closed" plus a
            # couple hundred lines of Chrome flags. Translate it into the one sentence
            # that actually helps, rather than making the user read the browser log.
            if "has been closed" in str(exc) or "exitCode=21" in str(exc):
                raise RuntimeError(
                    "Chrome couldn't open LUCY's profile -- another Chrome is still "
                    "using it. Quit any running LUCY from the tray and try again. "
                    f"(profile: {profile_dir})"
                ) from exc
            raise

        self.messages = [{"role": "system", "content": lucy.SYSTEM_PROMPT}]
        self.max_hops = int(self.config.get("max_tool_hops", 6))

    def _hotkey_held(self) -> bool:
        """True while the push-to-talk key is down. Used to interrupt playback."""
        try:
            import keyboard

            return keyboard.is_pressed(PushToTalkSTT._normalize_hotkey(self.hotkey))
        except Exception:
            return False

    def _voice_confirm(self, prompt: str):
        """Speak the confirmation and listen for a spoken yes/no. Returning None makes
        the gate fall through to the Windows dialog -- anything not clearly understood
        must not be treated as consent."""
        self.set_state("speaking", "Asking permission")
        self.tts.speak(prompt)
        self.set_state("listening", "Waiting for yes/no")
        try:
            heard = self.stt.listen(hotkey=self.hotkey, console=None)
        except Exception:
            return None
        self.gate.log_event(
            tool="confirm_heard", args={"text": heard}, url=None,
            risk="LOW", outcome="n/a", confirmed=None, reason=None,
        )
        return parse_yes_no(heard)

    # -- tray state ---------------------------------------------------------

    def set_state(self, state: str, status: str = None):
        self._state = state
        if status:
            self._status_text = status
        if self.icon:
            self.icon.icon = make_icon_image(STATE_COLORS.get(state, STATE_COLORS["idle"]))
            self.icon.title = f"LUCY -- {self._status_text}"

    # -- worker -------------------------------------------------------------

    def worker(self):
        try:
            self.build()
        except Exception as exc:
            self._fail("Startup failed", exc)
            return

        self.set_state("idle", f"Hold [{self.hotkey}] to talk")
        if self.icon:
            self.icon.notify(f"Ready. Hold [{self.hotkey}] anywhere to talk.", "LUCY")

        while not self.stop_event.is_set():
            try:
                self.set_state("idle", f"Hold [{self.hotkey}] to talk")
                text = self.stt.listen(hotkey=self.hotkey, console=None)
                if self.stop_event.is_set():
                    break
                if not text.strip():
                    continue

                self.gate.log_event(
                    tool="transcript", args={"role": "user", "text": text}, url=None,
                    risk="LOW", outcome="n/a", confirmed=None, reason=None,
                )
                self.set_state("thinking", f'"{text[:40]}"')

                reply = lucy.handle_turn(self.llm, self.browser, text, self.messages, self.max_hops)

                self.gate.log_event(
                    tool="transcript", args={"role": "assistant", "text": reply}, url=None,
                    risk="LOW", outcome="n/a", confirmed=None, reason=None,
                )
                self.set_state("speaking", reply[:40])
                # Barge-in: holding the push-to-talk key while she's talking cuts her
                # off. The loop then goes straight back to listen(), which sees the key
                # already held and starts recording immediately -- so interrupting and
                # asking the follow-up is one continuous motion, no second press.
                if self.tts.speak(reply, interrupt_check=self._hotkey_held):
                    self.gate.log_event(
                        tool="interrupted", args={"spoken_text": reply}, url=None,
                        risk="LOW", outcome="interrupted", confirmed=None, reason="user barged in",
                    )
            except Exception as exc:
                self._fail("Error while handling that", exc)

    def _fail(self, label: str, exc: Exception):
        detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        try:
            self.gate.log_event(
                tool="error", args={"label": label, "detail": detail}, url=None,
                risk="LOW", outcome="error", confirmed=None, reason=str(exc),
            )
        except Exception:
            pass
        self.set_state("error", label)
        if self.icon:
            self.icon.notify(f"{label}: {exc}"[:200], "LUCY")

    # -- menu ---------------------------------------------------------------

    def open_logs(self, *_):
        try:
            os.startfile(str(self.log_path.parent.resolve()))
        except Exception:
            subprocess.Popen(["explorer", str(self.log_path.parent.resolve())])

    def quit(self, *_):
        self.stop_event.set()
        # getattr guard: quitting during a failed startup means `browser` was never
        # assigned, and an AttributeError here would leave Chrome running and holding
        # the profile lock -- the exact state that makes the next launch fail.
        browser = getattr(self, "browser", None)
        if browser is not None:
            try:
                browser.close()
            except Exception:
                pass
        if self.icon:
            self.icon.stop()
        # The worker may be parked inside a blocking keyboard wait; it is a daemon
        # thread, so letting the process exit is the reliable way to end it.
        os._exit(0)

    def run(self):
        menu = pystray.Menu(
            pystray.MenuItem(lambda _: f"LUCY -- {self._status_text}", None, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Open log folder", self.open_logs),
            pystray.MenuItem("Quit", self.quit),
        )
        self.icon = pystray.Icon(
            "lucy",
            make_icon_image(STATE_COLORS["idle"]),
            "LUCY -- starting",
            menu,
        )
        threading.Thread(target=self.worker, daemon=True).start()
        self.icon.run()


def main():
    os.chdir(Path(__file__).parent)
    if already_running():
        info_box(
            "LUCY is already running.\n\n"
            "Look for her icon in the system tray, next to the clock "
            "(you may need to click the ^ arrow to show hidden icons).\n\n"
            "To restart her, right-click that icon and choose Quit first."
        )
        return
    LucyTray().run()


if __name__ == "__main__":
    main()
