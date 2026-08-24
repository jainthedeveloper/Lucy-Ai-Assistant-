"""Push-to-talk recording + transcription, with two interchangeable backends.

  groq  -- whisper-large-v3-turbo over Groq's free tier. Markedly more accurate on
           first pass than a CPU-sized local model, especially with an accent or
           background noise. Your voice clip is uploaded to Groq to be transcribed.
  local -- faster-whisper on this machine. Audio never leaves the laptop, no API key,
           works offline; accuracy depends on the model size you can afford to run.

`provider: auto` picks groq when GROQ_API_KEY is present and falls back to local
otherwise, so the assistant still hears you with no network.
"""

from __future__ import annotations

import os
import tempfile
import time
import wave
from typing import Optional

import numpy as np
import sounddevice as sd

GROQ_STT_MODEL = "whisper-large-v3-turbo"

# Below either of these, a clip is treated as "you didn't say anything" and never
# reaches Whisper -- see the note in listen() on silence hallucination.
MIN_RECORDING_SECONDS = 0.4
SILENCE_RMS_THRESHOLD = 0.004


class PushToTalkSTT:
    def __init__(
        self,
        provider: str = "auto",
        model_size: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
        samplerate: int = 16000,
        groq_model: str = GROQ_STT_MODEL,
        api_key_env: str = "GROQ_API_KEY",
        input_device=None,
    ):
        self.samplerate = samplerate
        # None = Windows' default capture device. Laptops often expose several
        # overlapping endpoints and default to one that isn't wired to the actual
        # microphone, so `mic_sweep.py` exists to find the index that has signal.
        self.input_device = input_device
        self.groq_model = groq_model
        self._local_model = None
        self._local_settings = (model_size, device, compute_type)

        api_key = os.environ.get(api_key_env)
        if provider == "groq" and not api_key:
            raise RuntimeError(f"voice.stt.provider is 'groq' but {api_key_env} is not set")
        self.provider = "groq" if (provider == "groq" or (provider == "auto" and api_key)) else "local"

        if self.provider == "groq":
            from groq import Groq

            self._groq = Groq(api_key=api_key)
        else:
            self._ensure_local_model()

    def _ensure_local_model(self):
        """Loaded lazily: the groq path never needs faster-whisper installed, and the
        model download only happens if local transcription is actually used."""
        if self._local_model is None:
            from faster_whisper import WhisperModel

            model_size, device, compute_type = self._local_settings
            self._local_model = WhisperModel(model_size, device=device, compute_type=compute_type)
        return self._local_model

    @staticmethod
    def _normalize_hotkey(hotkey):
        """Accepts either a key name ("f9") or a scan code (284). Scan codes are
        needed for keys whose name is ambiguous -- numpad Enter reports itself as
        "enter", identical to the main Enter, so binding by name would trigger on
        both. Run pick_hotkey.py to find the right value for a given physical key."""
        if isinstance(hotkey, int):
            return hotkey
        text = str(hotkey).strip()
        return int(text) if text.isdigit() else text

    def record(self, hotkey="f9", console=None) -> np.ndarray:
        """Blocks until `hotkey` is pressed, records while held, returns the mono
        float32 buffer once released. Requires the `keyboard` package's global hook,
        which on Windows may need the terminal running elevated to see key events in
        some setups -- see README."""
        import keyboard

        key = self._normalize_hotkey(hotkey)
        if console:
            console.print(f"[dim]Hold [{hotkey}] to talk, release to send...[/dim]")
        while not keyboard.is_pressed(key):
            time.sleep(0.01)

        frames: list[np.ndarray] = []

        def _callback(indata, frame_count, time_info, status):
            frames.append(indata.copy())

        with sd.InputStream(
            device=self.input_device,
            samplerate=self.samplerate,
            channels=1,
            dtype="float32",
            callback=_callback,
        ):
            while keyboard.is_pressed(key):
                time.sleep(0.01)

        if not frames:
            return np.zeros((0,), dtype="float32")
        return np.concatenate(frames, axis=0).flatten()

    def _write_wav(self, audio: np.ndarray) -> str:
        """float32 [-1,1] mono -> 16-bit PCM wav on disk. Written with the stdlib
        `wave` module so no extra audio dependency is needed just to hand Groq a file."""
        clipped = np.clip(audio, -1.0, 1.0)
        pcm16 = (clipped * 32767).astype("<i2")
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.samplerate)
            wf.writeframes(pcm16.tobytes())
        return path

    def _transcribe_groq(self, audio: np.ndarray) -> str:
        path = self._write_wav(audio)
        try:
            with open(path, "rb") as f:
                result = self._groq.audio.transcriptions.create(
                    file=(os.path.basename(path), f.read()),
                    model=self.groq_model,
                    language="en",
                )
            return (result.text or "").strip()
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    def _transcribe_local(self, audio: np.ndarray) -> str:
        model = self._ensure_local_model()
        segments, _info = model.transcribe(audio, language="en", vad_filter=True)
        return " ".join(seg.text.strip() for seg in segments).strip()

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size == 0:
            return ""
        if self.provider == "groq":
            try:
                return self._transcribe_groq(audio)
            except Exception as exc:
                # Network blip / rate limit shouldn't end the session: fall back to a
                # local model if one can be loaded, otherwise surface the real reason.
                print(f"[stt] Groq transcription failed ({exc}); trying local model")
                try:
                    return self._transcribe_local(audio)
                except Exception as local_exc:
                    print(f"[stt] local transcription unavailable too: {local_exc}")
                    return ""
        return self._transcribe_local(audio)

    def listen(self, hotkey="f9", console=None) -> str:
        """Records, then refuses to transcribe clips that are too short or too quiet
        to contain speech.

        This guard is not an optimization -- it is correctness. Whisper does not
        return an empty string for silence, it *hallucinates*: near-silent or
        sub-second audio reliably produces confident filler like "Thank you." or
        "Thanks for watching!" (an artifact of the caption data it was trained on).
        Handed straight to the LLM, that phantom text becomes a real user turn and
        the assistant answers a question nobody asked. Dropping the clip here is the
        only place that can tell the difference."""
        audio = self.record(hotkey=hotkey, console=console)

        duration = audio.size / float(self.samplerate) if audio.size else 0.0
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0

        if console:
            console.print(f"[dim]recorded {duration:.1f}s  level {rms:.4f}  peak {peak:.3f}[/dim]")

        if duration < MIN_RECORDING_SECONDS:
            if console:
                console.print(f"[yellow]Too short ({duration:.1f}s) -- hold the key while you speak.[/yellow]")
            return ""

        if rms < SILENCE_RMS_THRESHOLD:
            if console:
                console.print(
                    f"[yellow]No speech detected (level {rms:.4f}). Check the mic isn't muted "
                    f"or set to the wrong input device.[/yellow]"
                )
            return ""

        return self.transcribe(audio)


YES_WORDS = {"yes", "yeah", "yep", "yup", "correct", "confirm", "confirmed", "sure", "do it", "go ahead", "affirmative"}
NO_WORDS = {"no", "nope", "nah", "cancel", "stop", "don't", "do not", "negative", "abort"}


def parse_yes_no(text: str) -> Optional[bool]:
    """Returns True/False only on an unambiguous match, else None so the caller falls
    through to a typed confirmation -- misheard or off-topic speech must never be
    interpreted as consent for a HIGH-risk action."""
    normalized = (text or "").strip().lower().strip(".!?")
    if not normalized:
        return None
    if normalized in YES_WORDS or any(normalized.startswith(w + " ") for w in YES_WORDS):
        return True
    if normalized in NO_WORDS or any(normalized.startswith(w + " ") for w in NO_WORDS):
        return False
    return None
