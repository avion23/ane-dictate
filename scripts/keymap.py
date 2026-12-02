#!/usr/bin/env python3
"""Manage the HID remap that turns the MacBook dictation key into F18.

macOS handles the dedicated microphone/dictation key before an event tap can
reliably see it. Remapping at the HID layer converts it into an ordinary F18
key event, which the ane-dictate daemon's hotkey catches.
"""

from __future__ import annotations

import json
import subprocess
import sys


MIC_DICTATION_KEY = 0xC000000CF
OLD_GLOBE_FN_KEY = 0xFF00000003
F18_KEY = 0x70000006D

REPLACED_SOURCES = {MIC_DICTATION_KEY, OLD_GLOBE_FN_KEY}


def run_hidutil(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/usr/bin/hidutil", "property", *args],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def parse_hidutil_mappings(output: str) -> list[dict[str, int]]:
    if not output.strip() or output.strip() == "(null)":
        return []

    result = subprocess.run(
        ["/usr/bin/plutil", "-convert", "json", "-o", "-", "--", "-"],
        input=output,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if result.returncode != 0:
        print(result.stdout, end="", file=sys.stderr)
        return []

    mappings: list[dict[str, int]] = []
    for item in json.loads(result.stdout):
        try:
            mappings.append(
                {
                    "HIDKeyboardModifierMappingSrc": int(item["HIDKeyboardModifierMappingSrc"]),
                    "HIDKeyboardModifierMappingDst": int(item["HIDKeyboardModifierMappingDst"]),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return mappings


def current_mappings() -> list[dict[str, int]]:
    result = run_hidutil("--get", "UserKeyMapping")
    if result.returncode != 0:
        print(result.stdout, end="", file=sys.stderr)
        return []

    return parse_hidutil_mappings(result.stdout)


def without_managed_mappings() -> list[dict[str, int]]:
    return [
        mapping
        for mapping in current_mappings()
        if mapping["HIDKeyboardModifierMappingSrc"] not in REPLACED_SOURCES
    ]


def desired_mappings() -> dict[str, list[dict[str, int]]]:
    preserved = without_managed_mappings()
    preserved.append(
        {
            "HIDKeyboardModifierMappingSrc": MIC_DICTATION_KEY,
            "HIDKeyboardModifierMappingDst": F18_KEY,
        }
    )
    return {"UserKeyMapping": preserved}


def apply_mapping() -> int:
    result = run_hidutil("--set", json.dumps(desired_mappings(), separators=(",", ":")))
    if result.returncode != 0:
        print(result.stdout, end="", file=sys.stderr)
    return result.returncode


def reset_mapping() -> int:
    result = run_hidutil(
        "--set",
        json.dumps({"UserKeyMapping": without_managed_mappings()}, separators=(",", ":")),
    )
    if result.returncode != 0:
        print(result.stdout, end="", file=sys.stderr)
    return result.returncode


def status() -> int:
    result = run_hidutil("--get", "UserKeyMapping")
    print(result.stdout, end="")
    return result.returncode


def main(argv: list[str]) -> int:
    command = argv[1] if len(argv) > 1 else "apply"
    if command == "apply":
        return apply_mapping()
    if command == "reset":
        return reset_mapping()
    if command == "status":
        return status()
    print("Usage: keymap.py {apply|reset|status}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
