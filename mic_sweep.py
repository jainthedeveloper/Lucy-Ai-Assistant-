"""Record briefly from EVERY input device and report the signal level of each.

The default device reporting exact silence doesn't mean the machine has no working
mic -- laptops expose several overlapping capture endpoints (an AMD array, a Realtek
jack, per-channel splits) and Windows frequently defaults to one that is muted,
disabled, or simply not wired to the physical microphone.

Keep talking continuously the whole time this runs. Any device showing a level well
above 0.000 is the one to put in config.yaml.
"""

import time

import numpy as np
import sounddevice as sd

SECONDS_PER_DEVICE = 2.0
SAMPLERATE = 16000


def test_device(index: int, name: str):
    frames = []

    def _callback(indata, frame_count, time_info, status):
        frames.append(indata.copy())

    try:
        with sd.InputStream(
            device=index, samplerate=SAMPLERATE, channels=1, dtype="float32", callback=_callback
        ):
            time.sleep(SECONDS_PER_DEVICE)
    except Exception as exc:
        return None, str(exc)

    if not frames:
        return 0.0, None
    audio = np.concatenate(frames, axis=0).flatten()
    return float(np.sqrt(np.mean(np.square(audio)))), None


def main():
    devices = [(i, d) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]

    print("Testing {} input devices, {:.0f}s each.".format(len(devices), SECONDS_PER_DEVICE))
    print("TALK CONTINUOUSLY until it finishes -- count out loud, say anything.\n")
    time.sleep(1.5)

    results = []
    for index, d in devices:
        name = d["name"]
        print("  [{:>2}] {:<45}".format(index, name[:45]), end="", flush=True)
        rms, error = test_device(index, name)
        if error:
            print("unavailable ({})".format(error.split(":")[-1].strip()[:30]))
            continue
        bars = "#" * int(min(rms * 400, 30))
        flag = "  <-- WORKING" if rms > 0.004 else ""
        print("{:.4f} {:<30}{}".format(rms, bars, flag))
        results.append((rms, index, name))

    print()
    working = sorted([r for r in results if r[0] > 0.004], reverse=True)
    if not working:
        print("Every device returned silence.")
        print("That points at a hardware mute rather than software:")
        print("  - check for an Fn key with a crossed-out mic icon")
        print("  - Settings > System > Sound > Input: pick the device and raise its volume")
        print("  - Device Manager: confirm the mic isn't disabled")
        return

    rms, index, name = working[0]
    print("Best device: [{}] {}  (level {:.4f})".format(index, name, rms))
    print("\nAdd this to config.yaml under voice.stt:\n")
    print("    input_device: {}\n".format(index))


if __name__ == "__main__":
    main()
