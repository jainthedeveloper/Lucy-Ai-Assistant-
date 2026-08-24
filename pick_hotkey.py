"""Identify a key so it can be used as LUCY's push-to-talk hotkey.

Run it, press the key you want, and it prints the exact value to put in config.yaml.

Why this exists: several physically distinct keys report the SAME name to the
`keyboard` library -- the main Enter and the numpad Enter are both "enter", the digit
row and the numpad digits collide too. Only the scan code tells them apart, so for
those keys config.yaml needs the number, not the name.
"""

import keyboard

NUMPAD_SCAN_CODES = {
    82: "numpad 0", 79: "numpad 1", 80: "numpad 2", 81: "numpad 3", 75: "numpad 4",
    76: "numpad 5", 77: "numpad 6", 71: "numpad 7", 72: "numpad 8", 73: "numpad 9",
    83: "numpad .", 284: "numpad enter", 78: "numpad +", 74: "numpad -",
    55: "numpad *", 309: "numpad /",
}


def main():
    print("Press and hold the key you want to use for push-to-talk, then release it.")
    print("(Ctrl+C to quit)\n")

    event = keyboard.read_event(suppress=False)
    while event.event_type != keyboard.KEY_DOWN:
        event = keyboard.read_event(suppress=False)

    name = event.name
    scan = event.scan_code
    label = NUMPAD_SCAN_CODES.get(scan)

    print("  key name:   {!r}".format(name))
    print("  scan code:  {}".format(scan))
    if label:
        print("  identified: {}".format(label))

    # Characters YAML can't take as a bare scalar: `@` and backtick are reserved
    # indicators, and the rest are structural (quotes, comments, anchors, flow
    # collections). For any of these the scan code is the only safe form.
    yaml_unsafe = set("`@#&*!|>%{}[],\"'?:-")

    print()
    if label or name in ("enter", "shift", "ctrl", "alt"):
        print("This key shares its name with another key on the keyboard, so use the")
        print("scan code in config.yaml (a bare number, no quotes):")
        print("\n    hotkey: {}\n".format(scan))
    elif len(name) == 1 and name in yaml_unsafe:
        print("{!r} is a reserved character in YAML and won't parse unquoted,".format(name))
        print("so use the scan code in config.yaml instead:")
        print("\n    hotkey: {}\n".format(scan))
    else:
        print("Put this in config.yaml under voice.stt:")
        print("\n    hotkey: {}\n".format(name))


if __name__ == "__main__":
    main()
