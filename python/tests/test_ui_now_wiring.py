"""The now-playing pane is actually wired in: `restore()` builds and hides it.

`tests/test_ui_follow.py` proves the follow *logic*. That is not enough: every one
of those tests calls `nowBuild()` by hand, so they would all still pass on a page
whose pane never gets built, never gets hidden for Add romaji, and never starts
following. This test goes through the real `restore()` and `placeAudio()` — the
two functions the page already calls — and asserts the pane's state afterwards.

The `modes:`, `follow:` and `pairs:` blocks are sliced out of `web/index.html`
verbatim and run under node.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "web" / "index.html"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def _extract() -> str:
    """The three blocks `restore()` reaches through, plus the real `render()`.

    `render()` has no `// …:start` marker of its own, so it is sliced between its
    own signature and the function that follows it. It has to be the *real* one:
    it is where the pane gets rebuilt, and stubbing it would let the test pass on
    a page whose pane is never built.
    """
    text = PAGE.read_text("utf-8")
    parts = []
    for start, end in (("modes:start", "modes:end"),
                       ("follow:start", "follow:end"),
                       ("pairs:start", "pairs:end")):
        assert start in text, f"web/index.html has no `{start}` block"
        body = text.split(start, 1)[1].split(end, 1)[0]
        parts.append(body.split("\n", 1)[1])
    render = text.split("\nfunction render() {", 1)[1].split("\nfunction autosize", 1)[0]
    parts.append("function render() {" + render)
    return "\n".join(parts)


ROWS = [
    {"start": 0.0, "text": "待って", "loose": False},
    {"start": 0.0, "text": "matte", "loose": False},
    {"start": 10.0, "text": "僕は僕は", "loose": False},
]

JOB = {
    "id": "j1", "mode": "align", "stage": "done", "progress": 100, "error": "",
    "warnings": [], "note": "", "rows": ROWS, "plays_audio": True,
}

ROMAJI_JOB = dict(JOB, id="j2", mode="romaji", plays_audio=False,
                  rows=[{"start": 1.0, "text": "戯具", "loose": False}])


def _prelude(session: dict) -> str:
    # `state.sessions[mode]` is the wrapper the page stashes: the job plus this
    # tab's rows, selection and playhead. Passing the bare job here would silently
    # exercise the empty-tab branch and prove nothing.
    wrapped = {"job": session, "rows": session.get("rows", []),
               "sel": -1, "at": session.get("at", 0.0)}
    return f"""
const state = {{ job: null, rows: [], sel: -1, mode: "align",
                sessions: {{ align: {json.dumps(wrapped)} }}, timers: {{}}, queue: 0,
                playerJob: null, pending: null }};
const scrolls = [];
const makeNode = (tag = "div") => ({{
  tag, id: "", children: [], textContent: "", innerHTML: "", hidden: false, dataset: {{}},
  src: "", muted: true, currentTime: 0, readyState: 1, scrollTop: 0,
  clientHeight: 300, offsetTop: 0, offsetHeight: 30, listeners: {{}},
  rows: 1, value: "", style: {{}},
  classList: {{ _on: new Set(), add(c) {{ this._on.add(c); }},
               remove(c) {{ this._on.delete(c); }}, contains(c) {{ return this._on.has(c); }},
               toggle(c, on) {{ (on === undefined ? !this._on.has(c) : on) ? this._on.add(c) : this._on.delete(c); }} }},
  setAttribute(k, v) {{ this[k] = v; }}, getAttribute(k) {{ return this[k]; }},
  append(...kids) {{ for (const k of kids) {{ k.parentNode = this; this.children.push(k); }} }},
  addEventListener(t, fn) {{ (this.listeners[t] ??= []).push(fn); }},
  closest() {{ return this.parentNode; }},
  pause() {{}}, play() {{}}, load() {{}}, scrollIntoView() {{}},
  scrollTo(o) {{ scrolls.push(o); this.scrollTop = o.top; }},
}});
const nodes = {{}};
const $ = (id) => (nodes[id] ??= makeNode());
const panels = {{}};
for (const id of ["p-transcribe", "p-align", "p-romaji"]) {{
  const n = makeNode(); n.id = id; panels[id] = n; nodes[id] = n;
}}
const document = {{ getElementById: $, createElement: (t) => makeNode(t),
                    querySelectorAll: () => [] }};
const media = {{ matches: false, addEventListener() {{}} }};
const matchMedia = () => media;
const fmt = (s) => String(s);
const KEY = {{ transcribe: "t", align: "a", romaji: "r" }};
const PANEL = {{ transcribe: "p-transcribe", align: "p-align", romaji: "p-romaji" }};
function autosize(area) {{ area.style.height = area.scrollHeight + "px"; }}
function loadPreview() {{}}
function paintStatus() {{}}
function renderFiles() {{}}
function paintTabs() {{}}
function stopAudio() {{}}
"""


def _run(body: str, session: dict = JOB) -> dict:
    epilogue = """
(async () => {
const __out = await __body__;
process.stdout.write(JSON.stringify({
  out: __out,
  hidden: $("nowbox").hidden,
  followOn,
  pressed: $("now-follow").getAttribute("aria-pressed"),
  lines: $("now").children.map((li) => ({
    text: li.textContent,
    now: li.classList.contains("now"),
  })),
  nowIndex,
  sel: state.sel,
}));
})();
"""
    code = (_prelude(session) + _extract()
            + "\nconst __body__ = (async () => {" + body + "\n})();\n" + epilogue)
    result = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_restore_builds_the_pane_from_the_jobs_rows() -> None:
    """The sheet coming back must bring its now-playing pane with it."""
    out = _run("""restore();
      return $('now').children.map((li) => ({
        text: li.textContent,
        twin: li.children.map((c) => c.textContent),
      }));""")

    assert len(out["out"]) == 2      # two entries: a pair at 0 s, one line at 10 s
    assert out["hidden"] is False
    # The romaji twin is its own span (`.rw`), not appended text, because in the
    # real DOM `textContent` counts it either way but the styling depends on it.
    assert out["out"][0] == {"text": "待って", "twin": ["matte"]}
    assert out["out"][1] == {"text": "僕は僕は", "twin": []}


def test_restore_highlights_the_line_at_the_playhead() -> None:
    """A restored tab sits at its old playhead, so the pane must agree with it."""
    out = _run("$('player').currentTime = 10.0; restore(); return nowIndex;")

    assert out["out"] == 1
    assert [line["now"] for line in out["lines"]] == [False, True]


def test_an_empty_tab_hides_the_pane() -> None:
    """No sheet means no lyric is playing, so the box must not sit there empty."""
    out = _run("state.sessions = {}; restore(); return $('nowbox').hidden;")

    assert out["out"] is True


def test_add_romaji_hides_the_pane() -> None:
    """`plays_audio: false` — there is no playhead, so there is nothing to follow."""
    out = _run("restore(); return $('nowbox').hidden;", session=ROMAJI_JOB)

    assert out["out"] is True
    # And the pane must not come back still paused from another tab.
    assert out["followOn"] is True


def test_switching_tabs_rebuilds_the_pane_for_the_new_tab() -> None:
    """The pane mirrors whichever sheet is visible, not the one you left."""
    out = _run("""state.sessions.transcribe = state.sessions.align;
      switchMode("transcribe");
      return $('now').children.length;""")

    assert out["out"] == 2
