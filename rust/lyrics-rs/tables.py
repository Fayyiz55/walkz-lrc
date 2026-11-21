#!/usr/bin/env python3
"""Generate the codec tables `src/tables.rs` includes, from Python's own codecs.

Why a table and not a crate: `lyrics._decode` tries `utf-8-sig`, then `cp932`, then
`euc-jp`. Two Rust crates were measured against Python over every single byte, every
byte pair and a real lyric corpus, and neither is Python's codec:

* `encoding_rs` implements WHATWG Shift_JIS, not cp932. It rejects 1042 pairs cp932
  accepts (`\\xa0`, `\\xfd`..`\\xff`, and every pair whose lead is one of those), maps 6
  cp932 code points elsewhere (`a1f1` is `¢` U+00A2 in Python, `￠` U+FFE0 in WHATWG),
  and its EUC-JP accepts 459 pairs Python rejects and maps 6 characters differently.
* `encoding` (WINDOWS_31J) matches cp932's *mapping* exactly but differs on 1044
  acceptances, and its EUC-JP is off on 457 acceptances and 6 mappings.

`a1c1` alone decides it: it is `〜` (U+301C, the wave dash that appears in ordinary
Japanese lyric text) in Python and `～` (U+FF5E) in both crates. A port that gets that
wrong changes the lyric line, which changes the alignment.

So the tables are extracted from Python itself. They are data, not code: `tables.rs` is
four `include_bytes!` calls and a few index computations, and the `.bin` files are
committed beside it.

    .venv/bin/python rust/lyrics-rs/tables.py

Writes `cp932.bin` and `euc_jp.bin` to `data/`.
"""

from __future__ import annotations

import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent / "data"
NONE = 0xFFFF


def single(codec: str, byte: int) -> int:
    """The code point `bytes([byte])` decodes to, or NONE."""
    try:
        text = bytes([byte]).decode(codec)
    except UnicodeDecodeError:
        return NONE
    return ord(text) if len(text) == 1 else NONE


def cp932() -> bytes:
    """cp932: 256 single entries, then a 60-lead x 256-trail pair table.

    The lead range is Python's: `0x81`..`0x9f` and `0xe0`..`0xfc`. Every other byte
    is either a single character or invalid, which is why the decoder can pick by
    looking at one byte.
    """
    out = bytearray()
    for byte in range(256):
        out += struct.pack("<H", single("cp932", byte))
    leads = list(range(0x81, 0xA0)) + list(range(0xE0, 0xFD))
    # A 256-entry map from byte to pair-row index (or 0xFF), then the rows.
    row_of = bytearray([0xFF] * 256)
    for row, lead in enumerate(leads):
        row_of[lead] = row
    out += row_of
    for lead in leads:
        for trail in range(256):
            try:
                text = bytes([lead, trail]).decode("cp932")
            except UnicodeDecodeError:
                out += struct.pack("<H", NONE)
                continue
            out += struct.pack("<H", ord(text) if len(text) == 1 else NONE)
    return bytes(out)


def euc_jp() -> bytes:
    """EUC-JP: singles, two-byte pairs, and the `0x8f` three-byte form.

    Layout: 256 single entries, then 94 leads (`0xa1`..`0xfe`) x 256 trails, then the
    `0x8f` table as 94 x 94 entries. `0x8e` + `0xa1`..`0xdf` is covered by the pair
    table because `0x8e` is treated as a lead there.
    """
    out = bytearray()
    for byte in range(256):
        out += struct.pack("<H", single("euc_jp", byte))
    # Pairs: 0x8e and 0xa1..0xfe are leads, so 95 rows.
    leads = [0x8E] + list(range(0xA1, 0xFF))
    row_of = bytearray([0xFF] * 256)
    for row, lead in enumerate(leads):
        row_of[lead] = row
    out += row_of
    for lead in leads:
        for trail in range(256):
            try:
                text = bytes([lead, trail]).decode("euc-jp")
            except UnicodeDecodeError:
                out += struct.pack("<H", NONE)
                continue
            out += struct.pack("<H", ord(text) if len(text) == 1 else NONE)
    # The 0x8f three-byte form: second and third byte each 0xa1..0xfe.
    for second in range(0xA1, 0xFF):
        for third in range(0xA1, 0xFF):
            try:
                text = bytes([0x8F, second, third]).decode("euc-jp")
            except UnicodeDecodeError:
                out += struct.pack("<H", NONE)
                continue
            out += struct.pack("<H", ord(text) if len(text) == 1 else NONE)
    return bytes(out)


def main() -> None:
    for name, data in (("cp932.bin", cp932()), ("euc_jp.bin", euc_jp())):
        (HERE / name).write_bytes(data)
        print(f"{name}: {len(data)} bytes")


if __name__ == "__main__":
    main()
