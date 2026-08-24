"""Speech output: edge-tts (free, neural, no API key) with a pyttsx3 (offline Windows
SAPI) fallback if edge-tts can't reach the network. Keep replies short -- callers
should trim LLM output before passing it here, long TTS monologues are unpleasant."""

from __future__ import annotations

import asyncio
import os
import tempfile


class TTS:
    def __init__(self, voice: str = "en-US-AriaNeural", rate: str = "+0%"):
        self.voice = voice
        self.rate = rate
        self._pygame_ready = False
        self._pyttsx_engine = None

    def _ensure_pygame(self):
        if not self._pygame_ready:
            import pygame

            pygame.mixer.init()
            self._pygame_ready = True

    def warmup(self) -> None:
        """Pay the one-time audio and network setup costs during startup instead of
        on the user's first reply.

        Two separate costs: pygame.mixer.init() is ~0.5s, and the first edge-tts call
        of a session is ~2.5s slower than every subsequent one (DNS, TLS, and the
        websocket handshake to Microsoft's speech endpoint). Measured cold vs warm:
        3.8s then 1.2s. Synthesizing one throwaway word here moves that penalty off
        the first thing LUCY actually says.

        Runs on a background thread so startup isn't blocked, and swallows everything
        -- it's an optimization, and speak() works fine without it."""
        import threading

        def _warm():
            try:
                self._ensure_pygame()
            except Exception:
                pass
            try:
                path = self._run_async(self._synthesize("ready"))
                try:
                    os.remove(path)
                except OSError:
                    pass
            except Exception:
                pass

        threading.Thread(target=_warm, daemon=True).start()

    def speak(self, text: str, interrupt_check=None) -> bool:
        """Speaks `text`. Returns True if it was cut short by `interrupt_check`.

        `interrupt_check` is polled during playback; when it returns True, audio stops
        immediately. That is what makes barge-in possible -- the user can talk over
        LUCY mid-sentence instead of waiting for her to finish a wrong answer.

        Never raises. Speech is cosmetic: a TTS failure must not take down a working
        session, and both backends fail for boring environmental reasons (no network
        for edge-tts, no SAPI voice installed for pyttsx3)."""
        text = (text or "").strip()
        if not text:
            return False
        try:
            return self._speak_edge(text, interrupt_check)
        except Exception as edge_error:
            first_error = edge_error
        try:
            self._speak_offline(text)
        except Exception as offline_error:
            print(f"[tts] speech unavailable (edge: {first_error}; offline: {offline_error})")
        return False

    @staticmethod
    def _run_async(coro):
        """Runs `coro` on a fresh event loop in a worker thread.

        asyncio.run() raises "cannot be called from a running event loop" here:
        Playwright's sync API drives its own loop on the main thread for the life of
        the browser session, so by the time LUCY speaks, the main thread is never
        loop-free. A dedicated thread gets a clean loop of its own."""
        import threading

        box: dict = {}

        def _worker():
            loop = asyncio.new_event_loop()
            try:
                box["value"] = loop.run_until_complete(coro)
            except BaseException as exc:  # re-raised on the calling thread below
                box["error"] = exc
            finally:
                loop.close()

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        thread.join()
        if "error" in box:
            raise box["error"]
        return box["value"]

    def _speak_edge(self, text: str, interrupt_check=None) -> bool:
        import pygame

        path = self._run_async(self._synthesize(text))
        interrupted = False
        try:
            self._ensure_pygame()
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
            # 50ms poll: fast enough that cutting her off feels immediate, slow enough
            # not to spin the CPU while she talks.
            while pygame.mixer.music.get_busy():
                if interrupt_check is not None and interrupt_check():
                    pygame.mixer.music.stop()
                    interrupted = True
                    break
                pygame.time.wait(50)
        finally:
            try:
                # Windows keeps the mp3 file locked until the mixer releases it, so
                # unload before deleting or the temp file leaks every single reply.
                pygame.mixer.music.unload()
            except Exception:
                pass
            try:
                os.remove(path)
            except OSError:
                pass
        return interrupted

    async def _synthesize(self, text: str) -> str:
        """Collects audio chunks from stream() rather than calling save().

        They produce byte-identical mp3s, but save() gets dramatically slower as the
        text grows (measured: 1.2s vs 1.2s on a one-liner, 3.3s vs 1.3s on three
        sentences) because it does more than drain the socket. Draining stream()
        ourselves keeps synthesis flat at roughly a second no matter how long the
        reply is, which is most of the delay before LUCY starts talking."""
        import edge_tts

        communicate = edge_tts.Communicate(text, self.voice, rate=self.rate)
        fd, path = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)
        with open(path, "wb") as f:
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    f.write(chunk["data"])
        return path

    def _speak_offline(self, text: str) -> None:
        import pyttsx3

        if self._pyttsx_engine is None:
            self._pyttsx_engine = pyttsx3.init()
        self._pyttsx_engine.say(text)
        self._pyttsx_engine.runAndWait()
