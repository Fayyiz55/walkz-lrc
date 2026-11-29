"""The two-tab result area, run against the real page source.

The bug this pins: `#work` (player, tools, table, download) lived outside both
panels with one shared `state.job`, so a sheet produced by "Time my lyrics" was
painted under "Transcribe" — and a job finishing in the other tab repainted
whatever was on screen.

`tests/test_ui_pairs.py` covers the row operations of one sheet; this covers the
tab switching and polling around them. The page's `modes:` block is extracted
verbatim and run under node with the DOM, `render` and the fetches stubbed, so it
fails if the real handlers regress rather than a copy of them.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "web" / "index.html"
MODES = "modes:start", "modes:end"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def _extract() -> str:
    text = PAGE.read_text("utf-8")
    start, end = MODES
    body = text.split(start, 1)[1].split(end, 1)[0]
    body = body.split("\n", 1)[1]  # drop the rest of the start marker's own line
    # The end marker leaves the `// ` that precedes it on its line; code appended
    # after that would be commented out, and the test would silently pass.
    return body.rsplit("\n//", 1)[0]


ALIGN_JOB = {
    "id": "align1",
    "mode": "align",
    "stage": "done",
    "progress": 100,
    "warnings": [],
    "rows": [{"start": 1.0, "text": "待って"}, {"start": 1.0, "text": "matte"}],
}


def _prelude(align_job, sessions: dict | None = None, mode: str = "align") -> str:
    """A page turned on, with `align_job` open in the align tab unless told otherwise."""
    sessions = dict(sessions or {})
    if align_job:
        sessions.setdefault(
            "align",
            {"job": align_job, "rows": align_job["rows"], "sel": 0, "at": 0},
        )
    return f"""
const state = {{
  job: {json.dumps(align_job)},
  rows: {json.dumps(align_job["rows"] if align_job else [])},
  sel: {0 if align_job else -1},
  mode: {json.dumps(mode)},
  sessions: {json.dumps(sessions)},
  timers: {{}},
}};
const played = [];
const nodes = {{
  player: {{ currentTime: 0, muted: true, readyState: 1, src: "", hidden: false,
    setAttribute(k, v) {{ this[k] = v; }}, removeAttribute(k) {{ this[k] = null; }},
    addEventListener() {{}}, load() {{}}, pause() {{ played.push("pause"); }} }},
  preview: {{ hidden: true, textContent: "" }},
  hint: {{ innerHTML: "" }},
}};
const makeNode = () => ({{
  attrs: {{}}, children: [], textContent: "", innerHTML: "", hidden: false,
  classList: {{ _on: new Set(), add(c) {{ this._on.add(c); }},
               remove(c) {{ this._on.delete(c); }},
               contains(c) {{ return this._on.has(c); }},
               toggle(c, on) {{ on ? this._on.add(c) : this._on.delete(c); }} }},
  setAttribute(k, v) {{ this.attrs[k] = v; }},
  getAttribute(k) {{ return this.attrs[k]; }},
  append(child) {{ this.children.push(child); child.parentNode = this; }},
}});
const $ = (id) => (nodes[id] ??= makeNode());
const PANEL = {{ transcribe: "p-transcribe", align: "p-align", romaji: "p-romaji" }};
const KEY = {{ transcribe: "t", align: "a", romaji: "r" }};
const panels = ["p-transcribe", "p-align", "p-romaji"];
for (const id of panels) {{ const n = makeNode(); n.id = id; nodes[id] = n; }}
nodes["p-transcribe"].append($("work"));
const tabs = panels.map((id) => {{
  const tab = makeNode(); tab.dataset = {{ panel: id }}; return tab;
}});
const document = {{
  querySelectorAll: (selector) => (selector === ".tab" ? tabs : panels.map((id) => nodes[id])),
}};
let renders = 0;
function render() {{ renders += 1; }}
function renderFiles() {{}}
function loadPreview() {{}}
async function fetch() {{ return {{ text: async () => "", json: async () => ({{ stage: "queued" }}) }}; }}
function setSound(on) {{ $("player").muted = !on; }}
// `restore`/`openJob` also drive the now-playing pane, which lives in its own
// block with its own tests (`test_ui_follow.py`, `test_ui_now_wiring.py`). This
// file is about tabs, so the pane is a no-op here rather than a second copy of it.
function nowBuild() {{}}
function nowSync() {{ return -1; }}
function nowShow() {{}}
function setFollow() {{}}
let nowIndex = -1;
"""


def _run(body: str, job=ALIGN_JOB, sessions: dict | None = None, mode: str = "align") -> dict:
    epilogue = """
process.stdout.write(JSON.stringify({
  mode: state.mode,
  job: state.job && state.job.id,
  rows: state.rows,
  sel: state.sel,
  renders,
  sessions: Object.fromEntries(Object.entries(state.sessions).map(
    ([k, s]) => [k, s && s.job ? s.job.id : null])),
  workPanel: $("work").parentNode && $("work").parentNode.id,
  workOn: $("work").classList.contains("on"),
  src: $("player").src,
  muted: $("player").muted,
  playerHidden: $("player").hidden,
  hiddenTools: ["play-sel", "sound", "split", "add"].filter((id) => $(id).hidden),
  paused: played.filter((p) => p === "pause").length,
}));
process.exit(0);
"""
    code = _prelude(job, sessions, mode) + _extract() + body + epilogue
    result = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_switching_to_a_tab_with_no_job_shows_nothing() -> None:
    """The reported bug: the timed sheet stayed visible under Transcribe."""
    out = _run('restore(); switchMode("transcribe");')

    assert out["mode"] == "transcribe"
    assert out["rows"] == []
    assert out["job"] is None
    assert out["workOn"] is False, "an empty tab must not show the other tab's sheet"
    assert out["workPanel"] == "p-transcribe"
    assert out["paused"] == 1, "the other song must stop, its transport gone with the block"


def test_coming_back_does_not_reload_the_song() -> None:
    """Stripping the src on the way out made the player read `0:00 / 0:00` on return:
    a fresh source has no metadata, so the transport showed no duration at all."""
    out = _run('restore(); switchMode("transcribe"); switchMode("align");')

    assert out["src"] == "/api/jobs/align1/audio"
    assert out["paused"] == 1


def test_the_result_block_follows_the_tab() -> None:
    out = _run('switchMode("transcribe"); switchMode("align");')

    assert out["workPanel"] == "p-align"
    assert out["workOn"] is True
    assert out["src"] == "/api/jobs/align1/audio"


def test_switching_back_restores_the_sheet_and_the_selection() -> None:
    out = _run('switchMode("transcribe"); switchMode("align");')

    assert out["rows"] == ALIGN_JOB["rows"]
    assert out["sel"] == 0
    assert out["renders"] == 1


def test_switching_tabs_never_turns_the_sound_on() -> None:
    out = _run('switchMode("transcribe"); switchMode("align");')

    assert out["muted"] is True


def test_each_tab_keeps_its_own_job() -> None:
    sessions = {
        "transcribe": {"job": {"id": "t1", "mode": "transcribe", "stage": "done", "progress": 100, "warnings": [], "rows": []}, "rows": [], "sel": -1, "at": 0},
    }
    out = _run('switchMode("transcribe"); switchMode("align");', sessions=sessions)

    assert out["sessions"] == {"transcribe": "t1", "align": "align1"}
    assert out["job"] == "align1"
    assert out["rows"] == ALIGN_JOB["rows"]
    assert out["src"] == "/api/jobs/align1/audio"


def test_a_job_that_arrives_for_the_other_tab_shows_itself_there() -> None:
    """Upload from Time my lyrics, click Transcribe during the upload: the finished
    align job must appear in the align tab, not in the tab now on screen."""
    out = _run('openJob({id: "a2", mode: "align", stage: "queued", progress: 0, rows: []});')

    assert out["mode"] == "align"
    assert out["workPanel"] == "p-align"
    assert out["sessions"]["align"] == "a2"


def test_taking_over_a_tab_does_not_stream_the_old_song_first() -> None:
    """`openJob` used to call `switchMode`, which restored the tab's previous job and
    started streaming its audio a moment before the new song replaced it."""
    out = _run('openJob({id: "a2", mode: "align", stage: "queued", progress: 0, rows: []});')

    assert out["src"] == "/api/jobs/a2/audio"


def test_a_new_job_replaces_only_its_own_tab() -> None:
    sessions = {
        "transcribe": {"job": {"id": "t1", "mode": "transcribe", "stage": "done", "progress": 100, "warnings": [], "rows": []}, "rows": [], "sel": -1, "at": 0},
    }
    out = _run('openJob({id: "a2", mode: "align", stage: "queued", progress: 0, rows: []});', sessions=sessions)

    assert out["sessions"] == {"transcribe": "t1", "align": "a2"}


ROMAJI_JOB = {
    "id": "r1",
    "mode": "romaji",
    "stage": "done",
    "progress": 100,
    "warnings": [],
    "plays_audio": False,
    "rows": [{"start": 1.0, "text": "待って"}, {"start": 1.0, "text": "matte"}],
}


def test_the_romaji_tab_has_no_transport() -> None:
    """A job with no song must not offer a player, Play selected, Sound or the two
    playhead tools — every one of them would be a button that does nothing."""
    out = _run('openJob({id: "r1", mode: "romaji", stage: "done", progress: 100, '
               'plays_audio: false, warnings: [], rows: []});')

    assert out["mode"] == "romaji"
    assert out["workPanel"] == "p-romaji"
    assert out["playerHidden"] is True
    assert out["hiddenTools"] == ["play-sel", "sound", "split", "add"]


def test_a_song_tab_still_shows_its_transport() -> None:
    """The romaji job must not leave the shared block stripped for the other tabs."""
    out = _run('openJob({id: "r1", mode: "romaji", stage: "done", progress: 100, '
               'plays_audio: false, warnings: [], rows: []}); switchMode("align");')

    assert out["playerHidden"] is False
    assert out["hiddenTools"] == []


def test_three_tabs_each_keep_their_own_job() -> None:
    sessions = {
        "transcribe": {"job": {"id": "t1", "mode": "transcribe", "stage": "done", "progress": 100, "warnings": [], "rows": []}, "rows": [], "sel": -1, "at": 0},
        "align": {"job": {"id": "a1", "mode": "align", "stage": "done", "progress": 100, "warnings": [], "rows": []}, "rows": [], "sel": -1, "at": 0},
    }
    out = _run('switchMode("romaji"); switchMode("transcribe");', sessions=sessions)

    assert out["mode"] == "transcribe"
    assert out["sessions"]["transcribe"] == "t1"
    assert out["sessions"]["align"] == "align1", "the visible sheet is stashed, not lost"
    assert out["workPanel"] == "p-transcribe"


def test_a_job_that_fails_mid_poll_hides_the_block() -> None:
    """`poll` is where a failure arrives for a job that was accepted. The block must
    go, or an empty table sits there with a live Download button under it."""
    out = _run(
        'state.sessions.romaji = {job: {id: "r1", mode: "romaji", stage: "queued", '
        'progress: 40, plays_audio: false, warnings: [], rows: []}, rows: [], sel: -1, at: 0};'
        'openJob({id: "r1", mode: "romaji", stage: "queued", progress: 40, '
        'plays_audio: false, warnings: [], rows: []});'
        'fetch = async () => ({ ok: true, json: async () => ({id: "r1", mode: "romaji", '
        'stage: "failed", error: "that file has no timestamps", progress: 0, '
        'plays_audio: false, warnings: [], rows: []}) });'
        'await poll("romaji");',
        job=None,
        mode="transcribe",
    )

    assert out["workOn"] is False
    assert out["rows"] == []


def test_switching_to_a_failed_tab_hides_its_empty_table() -> None:
    failed = {"id": "bad", "mode": "romaji", "stage": "failed", "error": "no timestamps",
              "progress": 0, "plays_audio": False, "warnings": [], "rows": []}
    sessions = {"romaji": {"job": failed, "rows": [], "sel": -1, "at": 0}}
    out = _run('switchMode("romaji");', sessions=sessions)

    assert out["workOn"] is False
    assert out["rows"] == []
    assert out["job"] == "bad"
