"""A refresh keeps the job: the `resume`/`remember` path in the real page.

The bug this pins: the server keeps running a job, but the page forgot which one
it was, because the URL is always `/` and nothing asks the server what it has.
`GET /api/jobs` is a recorded 405, so the id has to be the page's own memory.

`tests/test_ui_mode.py` covers tab switching; this covers leaving the page and
coming back. The page's `modes:` block is extracted verbatim and run under node
with the DOM, `localStorage` and the fetches stubbed, so it fails if the shipped
handlers regress rather than a copy of them.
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


JOB = {
    "id": "align1",
    "mode": "align",
    "stage": "detecting",
    "progress": 52,
    "error": "",
    "warnings": [],
    "note": "",
    "rows": [],
    "plays_audio": True,
}

DONE = {
    "id": "align1",
    "mode": "align",
    "stage": "done",
    "progress": 100,
    "error": "",
    "warnings": [],
    "note": "",
    "rows": [{"start": 1.0, "text": "待って"}, {"start": 1.0, "text": "matte"}],
    "plays_audio": True,
}


def _prelude(stored: dict, replies: dict, mode: str = "transcribe") -> str:
    """A page loading from scratch, with whatever the last visit left behind.

    `stored` is the localStorage picture (`stt2lrc.job.<mode>` and `stt2lrc.mode`),
    `replies` maps a job id to the JSON the server answers, or to `None` for a 404.
    """
    return f"""
const state = {{
  job: null, rows: [], sel: -1, mode: {json.dumps(mode)},
  sessions: {{}}, timers: {{}}, queue: 0,
}};
const played = [];
const nodes = {{
  player: {{ currentTime: 0, muted: true, readyState: 1, src: "", hidden: false,
    setAttribute(k, v) {{ this[k] = v; }}, removeAttribute(k) {{ this[k] = null; }},
    addEventListener() {{}}, load() {{}}, pause() {{ played.push("pause"); }} }},
  preview: {{ hidden: true, textContent: "" }},
  hint: {{ innerHTML: "" }},
}};
// The files each tab has chosen, and the one dialog the clear path can open.
// `confirm` is recorded rather than answered so a test can say both "no click
// loses a sheet" and "an empty tab never asks".
const files = {{
  transcribe: {{ audio: null, lyrics: null }},
  align: {{ audio: null, lyrics: null }},
  romaji: {{ audio: null, lyrics: null }},
}};
const confirms = [];
let confirmSays = true;
function confirm(message) {{ confirms.push(message); return confirmSays; }}
const focus = [];
const makeNode = () => ({{
  attrs: {{}}, children: [], textContent: "", innerHTML: "", hidden: false,
  classList: {{ _on: new Set(), add(c) {{ this._on.add(c); }},
               remove(c) {{ this._on.delete(c); }},
               contains(c) {{ return this._on.has(c); }},
               toggle(c, on) {{ on ? this._on.add(c) : this._on.delete(c); }} }},
  setAttribute(k, v) {{ this.attrs[k] = v; }},
  getAttribute(k) {{ return this.attrs[k]; }},
  append(child) {{ this.children.push(child); child.parentNode = this; }},
  focus() {{ focus.push(this.id); }},
}});
const $ = (id) => {{
  if (!(id in nodes)) {{ const node = makeNode(); node.id = id; nodes[id] = node; }}
  return nodes[id];
}};
const PANEL = {{ transcribe: "p-transcribe", align: "p-align", romaji: "p-romaji" }};
const KEY = {{ transcribe: "t", align: "a", romaji: "r" }};
const panels = ["p-transcribe", "p-align", "p-romaji"];
for (const id of panels) {{ const n = makeNode(); n.id = id; nodes[id] = n; }}
nodes["p-transcribe"].append($("work"));
const tabs = panels.map((id) => {{
  const tab = makeNode(); tab.dataset = {{ panel: id }}; return tab;
}});
const document = {{
  getElementById: $,
  querySelectorAll: (selector) => (selector === ".tab" ? tabs : panels.map((id) => nodes[id])),
}};
let renders = 0;
function render() {{ renders += 1; }}
function renderFiles() {{}}
function loadPreview() {{}}
function setSound(on) {{ $("player").muted = !on; }}
// `restore`/`openJob` also drive the now-playing pane, which lives in its own
// block with its own tests (`test_ui_follow.py`, `test_ui_now_wiring.py`). This
// file is about surviving a refresh, so the pane is a no-op here.
function nowBuild() {{}}
function nowSync() {{ return -1; }}
function nowShow() {{}}
function setFollow() {{}}
let nowIndex = -1;

// localStorage, exactly as far as the page uses it.
const store = new Map(Object.entries({json.dumps(stored)}));
const localStorage = {{
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k),
  dump: () => Object.fromEntries(store),
}};
const REPLIES = {json.dumps(replies)};
const asked = [];
// `method` is kept separate from the URL: `clearTab` now issues a DELETE, and a
// fetch stub that ignores its init would make that indistinguishable from the
// polls and report a green test for a request the page never sent.
const calls = [];
let deleteFails = false;
async function fetch(url, init) {{
  asked.push(url);
  const method = (init && init.method) || "GET";
  calls.push(method);
  // A DELETE the test wants to fail: the tab must clear anyway.
  if (method === "DELETE" && deleteFails) {{
    return {{ ok: false, status: 404, json: async () => ({{ detail: "unknown job" }}) }};
  }}
  const id = url.split("/").pop();
  if (!(id in REPLIES) || REPLIES[id] === null) {{
    return {{ ok: false, status: 404, json: async () => ({{ detail: "unknown job" }}) }};
  }}
  return {{ ok: true, status: 200, json: async () => REPLIES[id] }};
}}
"""


def _run(body: str, stored: dict | None = None, replies: dict | None = None,
         mode: str = "transcribe") -> dict:
    epilogue = """
(async () => {
  await __body__;
  process.stdout.write(JSON.stringify({
    mode: state.mode,
    job: state.job && state.job.id,
    rows: state.rows,
    sel: state.sel,
    renders,
    sessions: Object.fromEntries(Object.entries(state.sessions).map(
      ([k, s]) => [k, s && s.job ? s.job.id : null])),
    stages: Object.fromEntries(Object.entries(state.sessions).map(
      ([k, s]) => [k, s && s.job ? s.job.stage : null])),
    stored: localStorage.dump(),
    asked,
    workOn: $("work").classList.contains("on"),
    status: {
      transcribe: $("status-t").innerHTML,
      align: $("status-a").innerHTML,
      romaji: $("status-r").innerHTML,
    },
    files: files,
    calls,
    playerJob: state.playerJob,
    confirms,
    focus,
  }));
  process.exit(0);
})().catch((e) => { process.stderr.write(String(e && e.stack || e)); process.exit(1); });
"""
    code = (_prelude(stored or {}, replies or {}, mode) + _extract()
            + "\nconst __body__ = (async () => {" + body + "})();\n"
            + epilogue)
    result = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_a_running_job_comes_back_after_a_refresh() -> None:
    """The reported symptom: refresh during a long job and the panel is empty."""
    out = _run("await resume();", stored={"stt2lrc.job.align": "align1"},
               replies={"align1": JOB})

    assert out["sessions"]["align"] == "align1"
    assert out["stages"]["align"] == "detecting"
    # The id is looked up once to find out what it is, then `openJob` polls it to
    # start the follow loop — so every request is for this job and nothing else.
    assert out["asked"], "the remembered id was never asked for"
    assert set(out["asked"]) == {"/api/jobs/align1"}


def test_resume_does_not_pull_the_user_onto_another_tab() -> None:
    """Restoring a background job must not move the visible tab under the user."""
    out = _run("await resume();", stored={"stt2lrc.job.align": "align1"},
               replies={"align1": JOB}, mode="transcribe")

    assert out["mode"] == "transcribe"
    assert out["job"] is None          # the visible tab has nothing to show
    assert out["sessions"]["align"] == "align1"


def test_a_remembered_job_in_the_visible_tab_paints_its_sheet() -> None:
    out = _run("await resume();", stored={"stt2lrc.job.align": "align1"},
               replies={"align1": DONE}, mode="align")

    assert out["mode"] == "align"
    assert out["job"] == "align1"
    assert out["rows"] == DONE["rows"]
    assert out["workOn"] is True


def test_a_remembered_tab_is_restored_before_the_job() -> None:
    """Otherwise the restored job lands in a tab the user is not looking at."""
    out = _run("restoreMode(); await resume();",
               stored={"stt2lrc.job.align": "align1", "stt2lrc.mode": "align"},
               replies={"align1": DONE}, mode="transcribe")

    assert out["mode"] == "align"
    assert out["job"] == "align1"
    assert out["rows"] == DONE["rows"]


def test_the_id_is_forgotten_when_the_server_no_longer_knows_it() -> None:
    """A restart empties the in-memory table, so a stale key must not linger."""
    out = _run("await resume();", stored={"stt2lrc.job.align": "align1"},
               replies={"align1": None})

    assert out["sessions"] == {}
    assert "stt2lrc.job.align" not in out["stored"]


def test_a_job_that_failed_while_away_is_not_painted_as_a_sheet() -> None:
    """An empty table with a live Download button reads as a success with no rows."""
    failed = dict(JOB, stage="failed", error="NoMatchError: nothing matched")
    out = _run("await resume();", stored={"stt2lrc.job.align": "align1"},
               replies={"align1": failed}, mode="align")

    assert out["sessions"] == {}
    assert out["workOn"] is False
    assert "stt2lrc.job.align" not in out["stored"]


def test_opening_a_job_remembers_it_so_the_next_refresh_can_find_it() -> None:
    out = _run("openJob(" + json.dumps(JOB) + ");",
               stored={}, replies={"align1": JOB}, mode="align")

    assert out["stored"]["stt2lrc.job.align"] == "align1"


def test_switching_tabs_remembers_which_one_is_visible() -> None:
    out = _run('switchMode("align");', stored={}, replies={}, mode="transcribe")

    assert out["mode"] == "align"
    assert out["stored"]["stt2lrc.mode"] == "align"


# ── Clear: back to an empty upload ─────────────────────────────────────────────
# The bug these pin: "clear" that only empties the table is undone by the next
# refresh, because `resume` finds the remembered id and paints the sheet back.
# `forget` is the clear; hiding the sheet is only the visible half of it.


def _clear(body: str, **kwargs) -> dict:
    """Resume the remembered job first, so there is a real sheet to clear.

    Without the `resume`, `clearTab` runs against an empty page: it finds no rows,
    asks no question and hides nothing — a test that passes without ever exercising
    the thing it claims to test.
    """
    return _run("await resume(); " + body, **kwargs)


def test_clear_removes_the_sheet_and_the_tab_it_was_bound_to() -> None:
    out = _clear('clearTab("align");', stored={"stt2lrc.job.align": "align1"},
                 replies={"align1": DONE}, mode="align")

    assert out["sessions"] == {}
    assert out["rows"] == []
    assert out["workOn"] is False
    assert "stt2lrc.job.align" not in out["stored"]


def test_a_cleared_sheet_does_not_come_back_on_the_next_refresh() -> None:
    """The regression. Every other assertion here is a detail of this one."""
    out = _clear('clearTab("align"); await resume();',
                 stored={"stt2lrc.job.align": "align1"}, replies={"align1": DONE},
                 mode="align")

    assert out["sessions"] == {}
    assert out["rows"] == []
    assert out["workOn"] is False


def test_clear_forgets_the_chosen_files_too() -> None:
    """A new upload starts from nothing, not from the song just cleared."""
    out = _clear(
        'files.align.audio = {name: "song.m4a"};'
        'files.align.lyrics = {name: "words.lrc"};'
        'clearTab("align");',
        stored={"stt2lrc.job.align": "align1"}, replies={"align1": DONE}, mode="align")

    assert out["files"]["align"] == {"audio": None, "lyrics": None}


def test_clear_empties_the_status_line_of_its_own_tab_only() -> None:
    """A "stem reused from cache" note belongs to the job, not to the empty tab."""
    out = _clear(
        '$("status-a").innerHTML = "stem reused from cache";'
        '$("status-t").innerHTML = "kept";'
        'clearTab("align");',
        stored={"stt2lrc.job.align": "align1"}, replies={"align1": DONE}, mode="align")

    assert out["status"]["align"] == ""
    assert out["status"]["transcribe"] == "kept"


def test_clearing_one_tab_leaves_the_other_tabs_job_alone() -> None:
    """One result block, three independent sheets — that is the point of them."""
    out = _clear(
        'state.sessions.transcribe = {job: {id: "t1", mode: "transcribe"}, rows: [], sel: -1, at: 0};'
        'clearTab("align");',
        stored={"stt2lrc.job.align": "align1", "stt2lrc.job.transcribe": "t1"},
        replies={"align1": DONE,
                 "t1": dict(DONE, id="t1", mode="transcribe")}, mode="align")

    assert "align" not in out["sessions"]
    assert out["sessions"]["transcribe"] == "t1"
    assert out["stored"]["stt2lrc.job.transcribe"] == "t1"
    assert "stt2lrc.job.align" not in out["stored"]


def test_clear_asks_before_throwing_away_rows() -> None:
    """The sheet is saved server-side, but forgetting the id makes it unreachable."""
    out = _clear('clearTab("align");', stored={"stt2lrc.job.align": "align1"},
                 replies={"align1": DONE}, mode="align")

    assert len(out["confirms"]) == 1
    assert "2 rows" in out["confirms"][0]


def test_a_declined_clear_changes_nothing() -> None:
    out = _clear('confirmSays = false; clearTab("align");',
                 stored={"stt2lrc.job.align": "align1"}, replies={"align1": DONE},
                 mode="align")

    assert out["sessions"]["align"] == "align1"
    assert out["stored"]["stt2lrc.job.align"] == "align1"
    assert out["workOn"] is True


def test_clearing_an_empty_tab_does_not_ask() -> None:
    """Nothing to lose, so no dialog — the confirm must not fire on a no-op."""
    out = _run('clearTab("romaji");', stored={}, replies={}, mode="romaji")

    assert out["confirms"] == []


def test_clear_moves_focus_off_the_button_it_just_hid() -> None:
    """`Clear` lives in `#work`; after the reset it is hidden, so focus must move."""
    out = _clear('clearTab("align");', stored={"stt2lrc.job.align": "align1"},
                 replies={"align1": DONE}, mode="align")

    assert out["focus"] == ["drop-a"]


def test_clearing_a_background_tab_does_not_steal_the_screen() -> None:
    """Clearing `romaji` while `align` is showing must not touch the screen."""
    out = _clear(
        'state.sessions.romaji = {job: {id: "r1", mode: "romaji"}, rows: [{start: 1, text: "x"}], sel: -1, at: 0};'
        'clearTab("romaji");',
        stored={"stt2lrc.job.align": "align1", "stt2lrc.job.romaji": "r1"},
        replies={"align1": DONE}, mode="align")

    assert "romaji" not in out["sessions"]
    assert "stt2lrc.job.romaji" not in out["stored"]
    assert out["rows"] == DONE["rows"]


def test_clear_asks_the_server_to_free_the_upload() -> None:
    """Clearing frees the ~30 MB the upload keeps, not just the table on screen.

    Before the route existed the bytes outlived every sheet until a restart; the
    node harness would not have noticed, because its `fetch` stub ignored the
    method and a DELETE looked exactly like the polls around it.
    """
    out = _clear('clearTab("align");', stored={"stt2lrc.job.align": "align1"},
                 replies={"align1": DONE}, mode="align")

    assert "DELETE" in out["calls"]
    assert "align1" in [url for url, call in zip(out["asked"], out["calls"])
                        if call == "DELETE"][0]


def test_clear_forgets_the_source_so_a_new_job_can_be_played() -> None:
    """`attachAudio` returns early when `playerJob` matches, so it must be reset."""
    out = _clear(
        'state.playerJob = "align1";'
        'clearTab("align");',
        stored={"stt2lrc.job.align": "align1"}, replies={"align1": DONE}, mode="align")

    assert out["playerJob"] is None


def test_a_failed_delete_still_clears_the_tab() -> None:
    """A server restart 404s a remembered id; that must not strand a finished sheet.

    The job must load *first*, or there would be no sheet to clear and this would
    pass without exercising the failure it claims to cover — so the reply for the
    GET is a real job and only the DELETE is made to fail.
    """
    out = _clear(
        'deleteFails = true;'
        'clearTab("align");',
        stored={"stt2lrc.job.align": "align1"}, replies={"align1": DONE}, mode="align")

    assert out["workOn"] is False
    assert out["rows"] == []
    assert "stt2lrc.job.align" not in out["stored"]
