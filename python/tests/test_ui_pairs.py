"""The paired-sheet editor operations, run against the real page source.

The nudge/merge/split/delete handlers only exist in the browser, and the 16-row
browser pass already showed why that is dangerous: they were written as if one
row were one lyric line, so on a Japanese sheet they ate the line above or
duplicated the romaji. Nothing in Python can see that.

So the marked `pairs:` block in `web/index.html` is extracted verbatim and run
under node, with `state`, `$`, `render` and `save` stubbed. The test therefore
fails if the real handlers regress, not a copy of them.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "web" / "index.html"
BLOCK = "pairs:start", "pairs:end"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def _extract() -> str:
    text = PAGE.read_text("utf-8")
    start, end = BLOCK
    body = text.split(start, 1)[1].split(end, 1)[0]
    return body.split("\n", 1)[1]  # drop the rest of the marker's own line


def _snapshot(
    name: str,
    rows: list[tuple[float, str]],
    selected: int = 0,
    at: float = 0.0,
    muted: bool = True,
    args: str = "",
) -> dict:
    """Load the real handlers, run one interaction, describe the page afterwards."""
    prelude = f"""
const state = {{ rows: {json.dumps([{"start": s, "text": t} for s, t in rows])}, sel: {selected} }};
const plays = [];
const nodes = {{ player: {{ currentTime: {at}, muted: {json.dumps(muted)}, play() {{ plays.push(1); }} }} }};
const makeNode = () => ({{ attrs: {{}}, children: [], classList: {{ toggle() {{}} }}, setAttribute(k, v) {{ this.attrs[k] = v; }} }});
const $ = (id) => (nodes[id] ??= makeNode());
function render() {{}}
function save() {{}}
function selectRow(index) {{ state.sel = index; }}
async function fetch() {{ return {{ text: async () => "", json: async () => ({{}}) }}; }}
"""
    epilogue = """
const target = %(name)r;
const handler = typeof globalThis[target] === "function"
  ? globalThis[target]
  : nodes[target].onclick;
handler(%(args)s);
process.stdout.write(JSON.stringify({
  rows: state.rows,
  sel: state.sel,
  plays: plays.length,
  at: nodes.player.currentTime,
  muted: nodes.player.muted,
  pressed: nodes.sound?.attrs["aria-pressed"] ?? null,
  label: nodes.sound?.textContent ?? null,
}));
"""
    code = prelude + _extract() + epilogue % {"name": name, "args": args}
    result = subprocess.run(
        ["node", "-e", code], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _run(name: str, rows: list[tuple[float, str]], selected: int = 0, at: float = 0.0) -> dict:
    """Apply one row operation and return the resulting sheet."""
    return _snapshot(name, rows, selected, at)["rows"]


PAIRED = [(1.0, "待って"), (1.0, "matte"), (5.0, "わかってよ"), (5.0, "wakatte yo")]


def test_merge_joins_japanese_with_japanese_and_romaji_with_romaji() -> None:
    rows = _run("merge", PAIRED, selected=1)  # selected on the romaji row

    assert rows == [
        {"start": 1.0, "text": "待って わかってよ"},
        {"start": 1.0, "text": "matte wakatte yo"},
    ]


def test_merge_from_the_japanese_row_gives_the_same_result() -> None:
    assert _run("merge", PAIRED, selected=0) == _run("merge", PAIRED, selected=1)


def test_split_keeps_both_rows_on_one_new_timestamp() -> None:
    rows = _run("split", PAIRED + [(9.0, "また"), (9.0, "mata")], selected=0, at=3.0)

    assert [row["start"] for row in rows[:4]] == [1.0, 1.0, 3.0, 3.0]
    assert rows[0]["text"] + rows[2]["text"] == "待って"
    assert rows[1]["text"] + rows[3]["text"] == "matte"


def test_delete_removes_the_pair_not_one_row() -> None:
    rows = _run("del", PAIRED, selected=1)

    assert rows == [{"start": 5.0, "text": "わかってよ"}, {"start": 5.0, "text": "wakatte yo"}]


def test_english_rows_are_untouched_by_the_pairing() -> None:
    english = [(1.0, "Boys"), (2.0, "be"), (3.0, "ambitious")]
    rows = _run("merge", english, selected=0)

    assert rows == [
        {"start": 1.0, "text": "Boys be"},
        {"start": 3.0, "text": "ambitious"},
    ]


def test_nudge_moves_the_pair_and_never_below_zero() -> None:
    rows = _run("nudge-left", PAIRED, selected=1)

    assert [row["start"] for row in rows] == [0.95, 0.95, 5.0, 5.0]


def test_nudge_from_either_row_gives_the_same_result() -> None:
    assert _run("nudge-right", PAIRED, selected=0) == _run("nudge-right", PAIRED, selected=1)


def test_time_cell_is_wired_to_the_silent_seek() -> None:
    """`seekTo` only helps if the time cell still calls it."""
    assert "time.onclick = () => seekTo(index);" in PAGE.read_text("utf-8")


def test_clicking_a_time_moves_the_playhead_without_playing() -> None:
    out = _snapshot("seekTo", PAIRED, selected=0, at=0.5, args="2")

    assert out["plays"] == 0, "selecting a line must not start the speaker"
    assert out["muted"] is True
    assert out["at"] == pytest.approx(4.85)


def test_clicking_a_time_still_selects_the_row() -> None:
    out = _snapshot("seekTo", PAIRED, selected=0, args="2")
    assert out["sel"] == 2
    assert out["plays"] == 0
    assert out["rows"][2]["text"] == PAIRED[2][1]


def test_sound_toggle_flips_the_player_and_its_own_state() -> None:
    off = _snapshot("sound", PAIRED)
    assert (off["muted"], off["pressed"], off["label"]) == (False, "true", "Sound: on")


def test_sound_toggle_turns_back_off() -> None:
    on = _snapshot("sound", PAIRED, muted=False)
    assert (on["muted"], on["pressed"], on["label"]) == (True, "false", "Sound: off")


def test_play_selected_actually_plays() -> None:
    out = _snapshot("play-sel", PAIRED, selected=1)

    assert out["plays"] == 1
    assert out["at"] == pytest.approx(0.85)


def test_focusing_a_textarea_does_not_rebuild_the_table() -> None:
    """Clicking lyric text must leave the textarea alive to receive typing.

    `area.onfocus` used to call `render()`, which empties `#rows` and builds new
    nodes; the textarea being focused was detached in the process, so the caret
    went nowhere and the browser dropped the keystrokes. The table was never
    saved because nothing was typed.
    """
    source = PAGE.read_text("utf-8")
    start = source.index("area.onfocus")
    end = source.index("area.oninput")

    assert "render()" not in source[start:end], "focus must not rebuild the table"
    assert "selectRow(index)" in source[start:end]
