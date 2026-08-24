"""Check that the microphone actually captures your voice, independent of LUCY.

Records 4 seconds unconditionally (no hotkey involved), prints a live level meter,
then transcribes the result the same way LUCY would. Use this to tell apart:

  - mic is dead / muted / wrong input device      -> bar stays flat while you talk
  - mic fine, hotkey timing is the problem        -> bar moves here, but LUCY hears nothing
  - both fine, transcription is the problem       -> bar moves, text comes back wrong
"""

import time

import numpy as np
import sounddevice as sd

DURATION = 4
SAMPLERATE = 16000


def main():
    print("Input devices:")
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            default = " (default)" if i == sd.default.device[0] else ""
            print("  [{}] {}{}".format(i, d["name"], default))

    print("\nRecording {} seconds -- talk normally now.\n".format(DURATION))

    frames = []

    def _callback(indata, frame_count, time_info, status):
        frames.append(indata.copy())
        level = float(np.sqrt(np.mean(np.square(indata))))
        bars = int(min(level * 400, 50))
        print("\r  [{:<50}] {:.4f}".format("#" * bars, level), end="", flush=True)

    with sd.InputStream(samplerate=SAMPLERATE, channels=1, dtype="float32", callback=_callback):
        time.sleep(DURATION)

    print("\n")

    if not frames:
        print("No audio captured at all -- the input stream produced nothing.")
        return

    audio = np.concatenate(frames, axis=0).flatten()
    rms = float(np.sqrt(np.mean(np.square(audio))))
    peak = float(np.max(np.abs(audio)))

    print("captured {:.1f}s   rms {:.4f}   peak {:.3f}".format(audio.size / SAMPLERATE, rms, peak))

    if rms < 0.004:
        print("\nThat is silence. The mic is muted, set to the wrong device, or")
        print("Windows is blocking mic access for this app.")
        print("Check: Settings > Privacy & security > Microphone.")
        return

    print("\nMic is working. Transcribing the same way LUCY does...\n")

    import lucy  # loads .env so GROQ_API_KEY is available
    from voice.stt import PushToTalkSTT

    stt = PushToTalkSTT(provider=lucy.load_config("config.yaml")["voice"]["stt"].get("provider", "auto"))
    print("  provider:", stt.provider)
    print("  heard:   ", repr(stt.transcribe(audio)))


if __name__ == "__main__":
    main()
