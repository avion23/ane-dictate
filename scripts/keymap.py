#!/usr/bin/env python3
"""Manage the HID remap that turns the MacBook dictation key into F18.

macOS handles the dedicated microphone/dictation key before an event tap can
reliably see it. Remapping at the HID layer converts it into an ordinary F18
key event, which the ane-dictate daemon's hotkey catches.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys

MIC_DICTATION_KEY = 0xC000000CF
OLD_GLOBE_FN_KEY = 0xFF00000003
F18_KEY = 0x70000006D

REPLACED_SOURCES = {MIC_DICTATION_KEY, OLD_GLOBE_FN_KEY}
SRC, DST = "HIDKeyboardModifierMappingSrc", "HIDKeyboardModifierMappingDst"
# Newer hidutil prints one "<registry id>  UserKeyMapping  <value>" row per HID service under this header.
SERVICE_TABLE_HEADER = re.compile(r"\ARegistryID\s+Key\s+Value\s*\n")
SERVICE_ROW = re.compile(r"^[0-9a-fA-F]+\s+UserKeyMapping\s+", re.MULTILINE)


class KeymapError(RuntimeError):
    """The current HID mapping could not be read; writing a new one would erase the user's other remaps."""


def run_hidutil(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/usr/bin/hidutil", "property", *args],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def parse_hidutil_mappings(output: str) -> list[dict[str, int]]:
    """Mappings in `hidutil property --get UserKeyMapping` output: one property list, or a table with one per
    HID service, whose union is returned because `--set` writes one mapping to every service. Raises
    KeymapError on anything it cannot account for: an entry dropped here would be deleted from the system by
    the next apply or reset."""
    header = SERVICE_TABLE_HEADER.match(output)
    if header is None:
        return parse_mapping_value(output)
    preamble, *values = SERVICE_ROW.split(output[header.end() :])
    if preamble.strip():
        raise KeymapError(f"unrecognized hidutil output: {preamble.strip()[:80]!r}")
    destinations: dict[int, int] = {}
    for value in dict.fromkeys(v.strip() for v in values):
        for mapping in parse_mapping_value(value):
            if destinations.setdefault(mapping[SRC], mapping[DST]) != mapping[DST]:
                raise KeymapError(f"HID services disagree on the mapping of key {mapping[SRC]:#x}")
    return [{SRC: src, DST: dst} for src, dst in destinations.items()]


def parse_mapping_value(output: str) -> list[dict[str, int]]:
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
        raise KeymapError(f"cannot parse the current key mapping: {result.stdout.strip()}")
    try:
        items = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise KeymapError(f"cannot parse the current key mapping: {error}") from error
    if not isinstance(items, list):
        raise KeymapError(f"current key mapping is not a list: {items!r}")

    mappings: list[dict[str, int]] = []
    for item in items:
        try:
            mapping = {SRC: int(item[SRC]), DST: int(item[DST])}
        except (KeyError, TypeError, ValueError) as error:
            raise KeymapError(f"unrecognized key mapping entry: {item!r}") from error
        if set(item) != {SRC, DST} or not all(0 <= usage < 1 << 64 for usage in mapping.values()):
            raise KeymapError(f"unrecognized key mapping entry: {item!r}")
        mappings.append(mapping)
    return mappings


def current_mappings() -> list[dict[str, int]]:
    result = run_hidutil("--get", "UserKeyMapping")
    if result.returncode != 0:
        raise KeymapError(f"hidutil could not read the current key mapping: {result.stdout.strip()}")
    return parse_hidutil_mappings(result.stdout)


def without_managed_mappings() -> list[dict[str, int]]:
    return [
        mapping
        for mapping in current_mappings()
        if mapping[SRC] not in REPLACED_SOURCES
    ]


def desired_mappings() -> dict[str, list[dict[str, int]]]:
    preserved = without_managed_mappings()
    preserved.append({SRC: MIC_DICTATION_KEY, DST: F18_KEY})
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
    try:
        if command == "apply":
            return apply_mapping()
        if command == "reset":
            return reset_mapping()
    except KeymapError as error:
        print(f"keymap.py: {error}; key mapping left unchanged", file=sys.stderr)
        return 1
    if command == "status":
        return status()
    print("Usage: keymap.py {apply|reset|status}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
