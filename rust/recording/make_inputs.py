"""Cases for the units whose result the recorder cannot read.

Two problems make the *generated* cases unusable for these units, and both are
fixed here rather than worked around in the recording:

1. `rust-anything record` writes a Python result by walking `__dict__`
   (`harness_py.rs:230`). Every result type this app returns is
   `@dataclass(slots=True)`, which has no `__dict__`, so a generated case records
   `{"$repr": "Segment"}` — the type name, not the value. `rust/recording/adapters.py`
   wraps those results as plain dicts, and `to-adapter-inputs.py` rewrites the
   *arguments* the unit recordings already collected, so the exercise set does not
   shrink. Those derived cases are the bulk of what follows.
2. Generated arguments are relative paths and unmatchable strings. A `write` case
   leaving `:` behind for the next `read` case to find made the recording depend on
   whether the tree was clean. The hand-authored cases added below use absolute
   fixture paths and real files instead.

Hand-authored cases also cover what the generator cannot invent: sung lyric pairs,
a line absent from the audio, an autojunk-length Latin line, and every `.lrc`
encoding and rounding edge in `rust/recording/fixtures/lrc/`.

    .venv/bin/python rust/recording/make-inputs.py

writes `inputs-fields.jsonl` and `inputs-audio.jsonl`; both feed one `record`
invocation each.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fixtures  # noqa: E402

HERE = Path(__file__).resolve().parent

# The unit recordings whose arguments feed the adapters. Kept in tree under
# `units/` so the derivation is reproducible from a clean checkout.
DERIVED_RECORDINGS = [
    HERE / "units" / name / "cases.jsonl" for name in ("lines", "align", "lrc")
]

LRC_FILES = [
    "plain.lrc",
    "plain-nl.lrc",
    "bom.lrc",
    "crlf.lrc",
    "metadata.lrc",
    "multi-tag.lrc",
    "carry.lrc",
    "old-format.lrc",
    "empty.lrc",
    "only-blank.lrc",
    "no-timestamp.lrc",
    "whitespace.lrc",
    "emoji.lrc",
    "greek.lrc",
    "bad-time.lrc",
    "negative.lrc",
    "dup.lrc",
    "backwards.lrc",
    "cp932.lrc",
    "invalid-utf8.lrc",
]

AUDIO_FILES = ["silence.mp3", "tone.flac", "tone.m4a", "alac.m4a"]

# Rows for the `write` cases: (name, rows, trailing_newline)
WRITE_ROWS = [
    ("empty", [], False),
    ("empty-nl", [], True),
    (
        "japanese",
        [
            {"time": 1.0, "text": "待って"},
            {"time": 2.5, "text": "わかってよ"},
        ],
        False,
    ),
    (
        "japanese-nl",
        [
            {"time": 1.0, "text": "待って"},
            {"time": 2.5, "text": "わかってよ"},
        ],
        True,
    ),
    (
        "carry",
        [
            {"time": 59.999, "text": "carry"},
            {"time": 60.0, "text": "up"},
            {"time": 60.004, "text": "down"},
        ],
        False,
    ),
    (
        "fallback",
        [
            {"time": -1.0, "text": "negative"},
            {"time": 9007199254740992.0, "text": "huge"},
            {"time": 0.0, "text": "zero"},
        ],
        False,
    ),
    (
        "unicode",
        [
            {"time": 1.0, "text": "テスト👍🏽 mix"},
            {"time": 2.0, "text": "ΣΊΣΥΦΟΣ"},
            {"time": 3.0, "text": "straße"},
            {"time": 4.0, "text": "a\rb"},
            {"time": 5.0, "text": "line\nbreak"},
        ],
        False,
    ),
    (
        "whitespace",
        [
            {"time": 1.0, "text": "  padded  "},
            {"time": 2.0, "text": "\ttab\t"},
            {"time": 3.0, "text": ""},
        ],
        False,
    ),
]


def word(text: str, start: float, end: float) -> dict:
    return {"$object": "Word", "attrs": {"text": text, "start": start, "end": end}}


def segment(text: str, start: float, end: float) -> dict:
    return {"$object": "Segment", "attrs": {"text": text, "start": start, "end": end}}


def line(time: float, text: str) -> dict:
    return {"$object": "Line", "attrs": {"time": time, "text": text}}


ALIGN = [
    # two sung phrases, a pause, then a third
    (
        [
            word("matte", 2.0, 2.2),
            word("wakatte", 2.3, 2.6),
            word("yo", 2.7, 2.9),
            word("boku", 10.0, 10.3),
            word("no", 10.4, 10.5),
            word("uta", 10.6, 10.9),
            word("o", 11.0, 11.1),
        ],
        ["待って わかってよ", "僕の歌を"],
        {"lead_in": -0.2},
    ),
    # a line the audio does not contain, between two that it does
    (
        [
            word("kimi", 5.0, 5.4),
            word("ga", 5.5, 5.6),
            word("toukuita", 5.7, 6.3),
            word("boku", 20.0, 20.3),
            word("wa", 20.4, 20.5),
        ],
        ["君が遠のいた", "間に合わないまま", "僕は"],
        {"lead_in": -0.2},
    ),
    # longer than difflib's 200-element autojunk cutoff: must still anchor, because
    # align.py passes autojunk=False (romaji.py does not — ADR-014)
    (
        [word("la", float(i), float(i) + 0.2) for i in range(120)],
        [" ".join(["la"] * 40)],
        {"lead_in": 0.0},
    ),
    # nothing matches: NoMatchError, through the adapter
    ([word("x", 0.0, 0.1)], ["まったくちがう"], {"lead_in": 0.0}),
    # no words at all: the other NoMatchError text
    ([], ["何か"], {"lead_in": 0.0}),
    # emoji and a Latin chorus
    ([word("test", 3.0, 3.4)], ["テスト👍🏽"], {"lead_in": 0.0}),
    # a positive lead-in must not push the first line before zero
    ([word("a", 0.01, 0.05)], ["あ"], {"lead_in": 0.5}),
    # explicit thresholds, at the edge of acceptance
    (
        [word("a", 1.0, 1.2), word("i", 1.3, 1.5), word("u", 1.6, 1.8)],
        ["あいう"],
        {"lead_in": 0.0, "min_confidence": 0.9, "min_coverage": 0.9},
    ),
    # thresholds low enough that a weak match is accepted
    (
        [word("a", 1.0, 1.2), word("i", 1.3, 1.5), word("u", 1.6, 1.8)],
        ["あいう", "かきく"],
        {"lead_in": 0.0, "min_confidence": 0.05, "min_coverage": 0.05},
    ),
    # empty lyric list: an empty Alignment, no error
    ([word("a", 1.0, 1.2)], [], {"lead_in": 0.0}),
    # ADR-024: a sheet where skipping a word beats substituting it. `asr` folds to
    # "aba" and the line to "bcab", so the DP must choose one gap plus two matches
    # over two substitutions; at GAP=10 the mapping flips and the line stops
    # anchoring at all. This is the only input found that pins `GAP` (mutation 2):
    # exhaustive search over 18,973 short string pairs found no witness for `SUB`.
    (
        [word("a", 0.0, 0.2), word("b", 0.3, 0.5), word("a", 0.6, 0.8)],
        ["bcab"],
        {"lead_in": 0.0, "min_confidence": 0.0, "min_coverage": 0.0},
    ),
    # ADR-024: exactly `MAX_DP_CELLS` cells (3750 * 3200 == 12,000,000), which is
    # where `cells <= MAX_DP_CELLS` and `cells < MAX_DP_CELLS` disagree about the
    # mapper. The two mappers return different mappings on this input, so the
    # reported coverage differs (0.6553 with the DP, 0.2188 with blocks) even
    # though the line still anchors. Generated once with `random.seed(5)` over
    # "ab"; inlined so the case is reproducible without the script.
    (
        [
            word(
                "bbabaaaabbabaaaabbabaaabaaaaaaaabbaaaabbabbaababbababbbbbabbaababbabbbabaaaaabbbbbabbabaabbabbabbbaaabbaaabaabbbbaaabbaaabaabbaabbababbbbbbbbaababbaabbbababbbbbbbaabbbbbbbbbbbbabbbaaabbbababbbaaabaaaabaaaaababaabbbbaaababbbbabababbbbabbbbaabbaaababababbbbabbbbbabbbbbabbbbabaababaababbabaabbabbbbaaabbbbabbbaaabbaaabbbbbbabbababbbbaabbbabaaabaaabbabbaaaaaabbaaabaaaaababaabaababbbbbaabababaabbaabbbaaabaaaababbbbaabaabaaabaabbabbbbbabbbbaaabaaaaaaaabbbabbbbbbbaaaaabbbabababaababbbaabbaabbbaaaaaaabbbabbbabaaaaabbababbaaabaaababaaabbaabbbbaaaabaaabaaaaaabbbbbaabbaaabbabbbaaabaabababaaabbaabbbabaabaaabbabababaabbbbaaaaaaabbbaabababbaaaabaabbbabbbabbabaabbaaabaaaaabbbbaababbabbaabbbaaabbaaabababbbaabaaabababbbbbaabbaabbaaabbbabaaaabbabaaabbbabbaabbbabaaabbbaaabaaabbabbabbbababaaababababaabaababbabaaaaaabababbaabaaaabbabaabbbaabaabbbabbaabbabbabbaabbbabaababaababbabaabbaaaabaabbbaaaabababbaaabbaaabbbbaabababababbababbbaaabaababaaabbbabaabaaabababbaababaabbbbbbaabaabaabaaaabaabaaabbabbbaabbbbbaabaababbbabbabaabaaaababbbbbaabbabbaabbaaabaababaababbaaaaaabbababbbbbbabbbbaabbabaababbbaaababbaabbbaaabbbbaabbbbbaaabaabaababbabbababbbbaabaaaababbaabababbabbaaaaaabbabbbbaaabaabaababbbbbabbbbaaababaaaaabbbababbbaaaabbbbbababbbbabaaababbbbbbbaababbbaaabaaaaababbabaaaabbbaabbabaababaaaaabbbbbaabaabaabaabaaabaabababbaabaaabbababbabaabbbaabbaaababbabaaabaabbababaabbbbbbabbbaabbaabaabaabbabbabaaaabbabbabbbaabababbbaabbabababbabbabaabbbbbabbabbaaabbabbbaaababaaaaabbbbaabbbabbbbaabbbaabbbbabbbbaabbbaababbbaabbabbaaababaababbbaaaababbaaabbabbaaaaabaaaabbbbabbabaababbaaababbababaaaabbabaabbbbbabbaaaaabaaaababaaaababbbaababbabaaabbbbbaabaaababaababbbabbaaaabbbbabbbabbabaabbabbabaababbbabbbbaabaaaabbaaabaaaabbaaabbbaabbbababaaabbbaababbabbbabbabaaabbabababbabaaaabbaabbaabbbaabbaaabbbaabbbabbabbbbabaabaaababbaaaaabbabbabbbaabbbababbabaaaabaabaabaabbababbabbabbbaabbbabbbaabbbbbbaaabaaabbabababaabbababbbbbbaaabbaabbbababbababbbaaabaabbaabbaaabbabaabbbbbbbbabbbabaaaabababbabbbbaaabaabbaaabaabaababaaaabbbaaabbbaabbaabababbbbbabbbbaaaababbbabbbaaaaaaaabbbbabaaabbabbabaaaabaaabbbbbababaaaabaabaabaabbaaaabbbabbaaaaaabbabbaaaabaabbababbabbabababaabbaabaaabbbabababaabbabaabbbabaabbabbbbabbabbaabbbbbaababaaaaabaabbbabbbbbaaaabaabbabbbbabbababababaabaabbabbaababababbbabaaaaabbbbaabaaabaababaabbaabbaaababbbaabaaaaabbbaabbbabbbbabaaabbabbabababbbaabbaababbbabbbbbaababbaabbaabbabbaabbaabaabbaabbabaabbabbaabbbaaaaaaabbbbbbbabaaabbaaaaababbbabaababaabaabbaaaababbaaabbbabbbbaaaaaabbaaaababbabaaabbabaabbabaaaaababbbaabbabbbbaabbbaaabbbaaabaaabaaaaabbbbaabbaaabbabbbbaababaabbbbbbbbbbababababbbbbbbbbbabbbaaabbbabaaaababbabbaabaabbbabaababbaabaabababaaaaababbabaabaaabbabbaababbaabbbbbbbaaabaaaaabababbabbbbbaabbbbaabababbbbabababaabbabbaaabbbbaaabbaabaabbaabaaabaaaabbaaaabbabaaaaaabbabaabbbabbbaaaaabaabaaababaaababbaababaaababbbbbababaabaabaabbbababbaababaabbbbbabaaaaabbababaaaaabaabaabbaaaabaaabbababbabbabaaaabbbbbbbabaababbaaabababbaaabbbaababaaaabbbaabbaababbbbbbabbabaababaaabbabaaababbbabaababaababbaaaabaaaababaaaaabbaaabbabbbaabaababaabaabbabaabbbbbbaababbabbabbbabaabbbbbaabbbaaabbaabbabababababaaabaababbbaaaaababbabaabaababaaabababbababbaabaabbabaaabbbababaaaababbabaaababaaaababbaabbabbbbabababaaabbabbabbbbaabaabaabbbabaabbbabbababbbaabaaababbabbabbabaabbaaabaaabbbabaaabbaabaabaaaaaabbabbabbaaabbababbbbaabbaaabaaaaaaabaabaabbaaaaababbabbbbaaaaaaaaabbaababbbaababbbaabbabaaaaabbbabbaaabbbaaaabaaaaabaaaaaaaabbbaabaabaabbaaaaaabbbbbababbaababaababbaaaababbaaaaaaaabbbabaabababaaaaabbbaaaaaababbbaabaaaaaabaabaaaabbabbabababbaabbabbbbaabbaaabbbabbabbabbbababaabaabaabaaaabbabaaaaabbbbbbaaaaaaabaababaabaababbbbbabaaaabbbaabbabaaaabaaaabbaaaaabbaaabaababbbbbaabbbbbbbabbababbaababbbaababbbaababbbbaabaabaaaabbaaaababbababbbaabbbbaabbbbbaa",
                0.0,
                10.0,
            )
        ],
        ["bbbabbbaabbaaaabbbbbbaabbaaaababbaabbaaabbbbabbbaabaababaaaaababbabbaaabaabababaaabbabbbabbbaabbabaabaabaabbbbbaaaabbabbaabbaabaabbbaaaaabbabaabbabbbbaaabbabaaabbbbbbbbbaabbaabaaaaababbaaabbbabaabbbabbbbbbbabbaabaaaababbaabaabaaaabbabbabbbabbababbabaabbbabbbaaabaabbbaabaabbaabbabbbbbabbaaaaababaabbbbbabaaabbbabbaabbbbaabbaaaaaaaaaaaababbbabaabaaababbaabababbbbbabbbbbbaaaaaabaaabbaaaaabaaaababababaaaabbaaaabaaaaabaababbbbaabaaabaaaaaaababbaabaaaabbbaaabababaaaabbbabababbbaaabbbbbbababbbabaababaaaaababbbabaaaababbaaabbbabaababbbaabbabaababaabbbbbbabaaaaabbbbbbbababbbaababaabbbbaabbbaaabbbaabbbbabaaaabbabbaaaaababbabbababbaabbbbaabaabbbababbaabbaaaaaaaabaaababbaaababbbbbababababababbbbbaababbbbbbabbbbaaaababbaababbbbabbaaaaaabaaababbbabbbabaaaabbababaabaababbabbbbaaabbababbaabbbbbabaaaabbabbbaaababbbaaaababbababaaaaaabababaabbbbbabbabbababbabaabbababbabaababbbbaaabbaabababbabbbaaabbbaaababaabbbaaaaaabbbbabbbbaaaaaabbbabbbbbbaabbaaaabbbabaababbbaaaabbbabaabaababbaabbaaabbaaabbbbbaabbbbabaababbabaabaabaaaaabbabababaaababababaabbbaaabbbabbabbaaabaabaaaabaabbababbbabbbbaaabbaaabbbbbaaaabbbaaabababbbababbaabaaaaaaaabaababaabbbaabaaababaaaabababbabbbbabbbbabbababbabbbbbaaaaababaaaaaabaaababbbabaaaaaaabaaabaababaabbaaaaaabbbbabaaabaabbbaaabbbbbbaabaaaabbbbaaabbbbabbabbaaaaaabaaababbbababbbbababbabaaabbbbbbaabbaaabbbbbaaaaaaaabbbbbaaabbababbbbbabbabababababbabaababaabbaababbbbaaabbaaabbaabbaaabbaaabaababbaababaaaabaaabbbaaaaaababaababaaaabbbbabbababbaabbbaaaabaaaaaabbbbbabbbbbabbbaabaaaaabbaababbbabaabbbbbaaaabbaabbbabbabbaababbabbbaaaaaabababababbbaaababbaaababaaaaaabababbbbababbbbbaabaaaabbaababaaabbaabbbbbaababaabbaababbbbabbbaaabaabbbaaaabbabbbabaabaaabbbaabbbbaabbbaabaaaabbbaaabababaabbabbbbaaaabbaaababaaabbabbbbbbabbbbbaaaaaabbabbbbbaabbbabbaabbbbbabaabaabbabbbbbaabbabaaaabbbaaaaaabbaaabbaaaaabaaabbbbbbbbabbbbaaababbaaaaabbaaabbbbbaabbbababbbbbbbbbaabbabbabaaaabbbbbbaaabbbabababbaabbbabaaaaabbbbaaaaaabbbabbabaaabaaaabbbababbbbaaabaaaaaabbbaabaababaabbabbabaaabaabaabbbbaaabbaabaaabaabbbbbaabbaaaababaaababbaaaabaababbbaaababaaaaaaaabaabbaabbbabbaaababbbbbabababaabaaabababbbbbaabababaaaabbabbbbbbbbbaaababbababbbbbaabbaabbababaaaaabababbabaabaaaabbabbbaaabbaabaaababbabaababaaababaaabaaaabaababaaabbaaabbabbbabbbbaaaaabbabbbaaabbaabbbaaabbbabbabaabaaaaabbaaabbbbbaabbababaaababaabbbaabbabbbabbababababaabbabaabaaaabbbaaabaaaabbbaabbbbabbbaabbabbabababaabbababbbaaabaaabbabbabaababbbababbabbbbaaabaababbbbbbabbbbaabbbaabaababbaaabbaaabbabbbabbbaaaababbababbaaabbabbbaaabbbbbaabbbaabaaaababababbaaaabbbabaaaabbbbaaaabababababbbaaaabbbbbabababbbabababbababbaabbbbbbababababbaababaaaaaaaabbbbbaabbbbabbabaabbabbabaaaaabaabbbbabaababaaabbababaaaabbaaaaaaabababaaaaaaababbabbbaababbbaaaaaaaabbabbbbababbabaaabbbbaabaabbbbbbbabbbabbabbbbaabbababbbbaaababbabaaaabbaabababbabbbbbaaaababbbbbbababbaaaababaaababbbaaaabaaabbababbaabaabaaabbaabbbbababbaaabaaababbbabbbababbbabbabbaaabaabaabbaaabbaaaabaaabaababbabbaabbbbabbbbbabbaaabababababbbaaababbabaaaabbaaabbababbabaaabbbbbbbaaaaababababaaaabbbbabbaabaaaaaabbbbbbabaaaabbabaaabbaaaabbbbbabaaaabaabaabbbaaababbabaaababbbabbaabaaabbbbababbbabaaaababaabbbbbaababaaabababbababbbbbbbabaabababbabbbaabaabbbbabbbabaaabbbabbaaaabbbbabaaa"],
        {"lead_in": 0.0, "min_confidence": 0.0, "min_coverage": 0.0},
    ),
    # ADR-024: two match clusters more than `LONG_WORD` apart, where the later one is
    # denser. `max(clusters, key=density)` must take the second; forcing the first
    # anchors the line at the sparse cluster instead (mutation 8).
    (
        [
            word("a", 0.0, 0.2),
            word("b", 0.3, 0.5),
            word("c", 10.0, 10.2),
            word("d", 10.3, 10.5),
            word("e", 10.6, 10.8),
            word("f", 10.9, 11.1),
        ],
        ["abcdef"],
        {"lead_in": 0.0, "min_confidence": 0.0, "min_coverage": 0.0},
    ),
    # one very long ASR word (LONG_WORD) and a repeated lyric line
    (
        [word("aaaaaaaaaaaaaaaaaaaa", 1.0, 4.0), word("b", 4.1, 4.2)],
        ["ああああああああああ", "ああああああああああ"],
        {"lead_in": 0.0},
    ),
    # Must be hand-authored, not derived: `tests/test_align.py` has the same case,
    # but `record` writes its `Word` arguments as `{"$repr": "Word"}` (the
    # dataclass has no `__dict__`), so the derived copy is unusable — every
    # `$object` is missing and the adapter rejects it. This is the only case that
    # reaches `_map_with_blocks`, and so the only thing gating its `autojunk=False`
    # (ADR-014). `len(asr) * len(lyric)` must stay above `align.MAX_DP_CELLS`.
    (
        [word(token, i * 0.22, i * 0.22 + 0.2)
         for i, token in enumerate(("la li " * 700 + "matte wakatte yo " * 200).split())],
        ["la li"] * 500 + ["matte wakatte yo"] * 150,
        {"lead_in": 0.0},
    ),
    # ADR-041: `duration_lead` is a fraction of the *first covered word's own*
    # duration, so the correction differs line by line. That is the whole claim, and
    # no other case can see it: with a uniform word length every line moves the same
    # amount and the port would pass with a constant added instead. Here line 1
    # starts on a 0.2 s word and line 2 on a 0.6 s one.
    (
        [word("a", 1.0, 1.2), word("i", 1.3, 1.5), word("u", 5.0, 5.6)],
        ["あい", "う"],
        {"lead_in": 0.0, "duration_lead": 0.5},
    ),
    # ...and the same sheet with the parameter off, so the difference is the shift
    # and not a different anchoring.
    (
        [word("a", 1.0, 1.2), word("i", 1.3, 1.5), word("u", 5.0, 5.6)],
        ["あい", "う"],
        {"lead_in": 0.0, "duration_lead": 0.0},
    ),
    # A shift that must not invert a line or eat the next one's start: the word is
    # longer than the gap to the following line.
    (
        [word("a", 1.0, 2.6), word("b", 2.7, 2.8)],
        ["あ", "い"],
        {"lead_in": 0.0, "duration_lead": 1.0},
    ),
]

BUILD_LINES = [
    ([], {}),
    ([word("待って", 0.0, 0.5), word("わかってよ", 0.6, 1.2)], {"lead_in": -0.2}),
    # the same word three times: collapse_repeats territory
    (
        [word("僕は", 2.0, 2.3), word("僕は", 2.4, 2.7), word("僕は", 2.8, 3.1)],
        {"lead_in": 0.0},
    ),
    # a silent gap longer than the new-line threshold
    ([word("a", 0.0, 0.4), word("b", 5.0, 5.4)], {"lead_in": 0.0}),
    # a word that runs backwards
    ([word("back", 3.0, 1.0), word("fwd", 3.5, 3.9)], {"lead_in": 0.0}),
    # very long single ASR word
    ([word("a" * 40, 0.0, 2.0)], {"lead_in": 0.0}),
    # Japanese with a Latin chorus
    (
        [word("待って", 0.0, 0.5), word("la", 0.6, 0.8), word("la", 0.9, 1.1)],
        {"lead_in": 0.0},
    ),
    # lead_in larger than the first word's start
    ([word("a", 0.1, 0.2), word("b", 0.3, 0.4)], {"lead_in": 5.0}),
]

COLLAPSE = [
    ([], {}),
    ([segment("あ", 0.0, 0.5)], {}),
    ([segment("あ", 0.0, 0.5), segment("あ", 0.5, 1.0), segment("い", 1.0, 1.5)], {}),
    (
        [segment("あ", float(i), float(i) + 1.0) for i in range(4)],
        {"limit": 2},
    ),
    (
        [segment("あ", 0.0, 0.5), segment("い", 0.5, 1.0), segment("あ", 1.0, 1.5)],
        {"limit": 0},
    ),
    # Latin repeats, which are not a chorus
    (
        [segment("la", 0.0, 0.5), segment("la", 0.5, 1.0), segment("la", 1.0, 1.5)],
        {},
    ),
    (
        [
            segment("待って", 0.0, 0.5),
            segment("待って", 0.5, 1.0),
            segment("わかってよ", 1.0, 1.5),
            segment("わかってよ", 1.5, 2.0),
        ],
        {"limit": 1},
    ),
]

PARSE_TEXT = [
    "",
    "\n\n",
    "just text, no timestamps",
    "[00:01.00]a\n[00:02.50]b",
    "[00:01.00]a\n[00:02.50]b\n",
    "[00:01.00][00:03.00]two tags\n[00:02.00]one",
    "[ti:Song]\n[ar:Artist]\n[al:Album]\n[by:me]\n[00:01.00]a",
    "[00:59.999]carry\n[01:00.001]up",
    "[00:01.5]half\n[00:02]whole\n[00:03:25]colon",
    "[00:60.00]over\n[99:99.99]way over",
    "[-00:01.00]negative\n[00:01.00]normal",
    "\ufeff[00:01.00]bom\n[00:02.00]two",
    "[00:00.10]one\r\n[00:00.20]two\r\n",
    "[00:01.00]  padded  \n[00:02.00]\t",
    "[00:01.00]テスト👍🏽 mix\n[00:02.00]ΣΊΣΥΦΟΣ",
    "[00:01.00]a:b:c\n[00:02.00]trailing.\n[00:03.00]a.b.c",
    "[1:2.3]short\n[001:02.03]longer",
]


def write_jsonl(name: str, cases: list[dict]) -> None:
    path = HERE / name
    # De-duplicate by content, keeping the first occurrence. A derived case and a
    # hand-authored one can describe the same call (the long-song fallback case
    # arrives both ways), and recording it twice only doubles the replay time.
    seen: set[str] = set()
    unique: list[dict] = []
    for case in cases:
        key = json.dumps(case, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        unique.append(case)
    path.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in unique) + "\n", "utf-8"
    )
    dropped = len(cases) - len(unique)
    note = f" ({dropped} duplicate{'s' if dropped != 1 else ''} dropped)" if dropped else ""
    print(f"{len(unique):5d} cases -> rust/recording/{name}{note}")


def main() -> int:
    # The arguments the unit recordings collected, rewrapped by the adapters.
    # Reuses `to_adapter_inputs.py` so there is one copy of that rewrite.
    import to_adapter_inputs as derived

    fields: list[dict] = derived.rewrite_recordings(DERIVED_RECORDINGS)

    for words, lines, kwargs in ALIGN:
        fields.append({"fn": "align_fields", "args": [words, lines], "kwargs": kwargs})

    for words, kwargs in BUILD_LINES:
        fields.append({"fn": "build_lines_fields", "args": [words], "kwargs": kwargs})

    for segs, kwargs in COLLAPSE:
        fields.append(
            {"fn": "collapse_repeats_fields", "args": [segs], "kwargs": kwargs}
        )

    for text in PARSE_TEXT:
        fields.append({"fn": "parse_fields", "args": [text]})

    # One `read` per fixture file, at an absolute path. `read`/`write` also appear
    # in the derived set, but those arguments are relative paths from a generator,
    # which is what made the recording depend on leftover files.
    for name in LRC_FILES:
        fields.append({"fn": "read_fields", "args": [fixtures.lrc_fixture(name)]})

    for name, data, trailing in WRITE_ROWS:
        fields.append(
            {
                "fn": "write_fields",
                "args": [data, fixtures.out(f"{name}.lrc")],
                "kwargs": {"trailing_newline": trailing},
            }
        )

    audio: list[dict] = []
    for name in AUDIO_FILES:
        audio.append({"fn": "probe_fields", "args": [fixtures.audio_fixture(name)]})
    for name in AUDIO_FILES:
        audio.append(
            {
                "fn": "decode_fields",
                "args": [fixtures.audio_fixture(name), fixtures.out(name + ".wav")],
            }
        )
    for name in AUDIO_FILES:
        audio.append(
            {
                "fn": "preview_fields",
                "args": [fixtures.audio_fixture(name), fixtures.out(name + ".mp3")],
            }
        )

    # `preview` short-circuits when the destination already holds a file over
    # 1 KB, returning it untouched without probing or transcoding. That branch is
    # invisible to every case above, because each one clears its target first.
    audio.append(
        {
            "fn": "preview_existing_fields",
            "args": [fixtures.audio_fixture("tone.flac"), fixtures.out("stale.mp3")],
        }
    )

    write_jsonl("inputs-fields.jsonl", fields)
    write_jsonl("inputs-audio.jsonl", audio)
    return 0


if __name__ == "__main__":
    sys.exit(main())
