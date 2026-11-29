"""The "now playing" pane and its playback follow, against the real page source.

Two things this pins, both of which are invisible to the Python side:

* a Japanese line and its romaji twin are **one** lyric entry, so follow must
  light them together, not twice in a row;
* following must never move the *edit* selection. `state.sel` is where your
  cursor is; a playhead that grabs it mid-typing is worse than no follow at all.

The marked `follow:` block in `web/index.html` is sliced out verbatim and run
under node with a small DOM stub, so this fails when the shipped handlers
regress, not when a copy of them does. Same technique as `test_ui_pairs.py`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "web" / "index.html"
BLOCK = "follow:start", "follow:end"
# The pane groups rows with `toEntries()`, which lives in the `pairs:` block: a
# Japanese line and its romaji twin are one lyric. Loading both blocks is the
# honest picture — the follow behaviour is only correct *because* of that rule.
PAIRS = "pairs:start", "pairs:end"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def _slice(marker: tuple[str, str]) -> str:
    text = PAGE.read_text("utf-8")
    assert marker[0] in text, (
        f"web/index.html has no `{marker[0]}` block — the shipped page regressed"
    )
    body = text.split(marker[0], 1)[1].split(marker[1], 1)[0]
    return body.split("\n", 1)[1]  # drop the rest of the marker's own line


def _extract() -> str:
    return _slice(PAIRS) + "\n" + _slice(BLOCK)


# A JP line and its romaji share a timestamp; the second pair starts at 10 s.
ROWS = [
    {"start": 0.0, "text": "待って", "loose": False},
    {"start": 0.0, "text": "matte", "loose": False},
    {"start": 10.0, "text": "何でもないから", "loose": False},
    {"start": 10.0, "text": "nandemonai kara", "loose": False},
    {"start": 20.0, "text": "僕は僕は", "loose": False},
]

# Ten 30 px lines in a 300 px viewport: ten visible, so line 11 is the first that
# has to scroll.
LINE_H = 30
VIEW_H = 300


def _prelude(rows: list[dict], sel: int = 1, calm: bool = False,
             at: float = 0.0, scrubbed: bool = False) -> str:
    return f"""
const state = {{ job: {{ id: "j1", mode: "align" }}, rows: {json.dumps(rows)}, sel: {sel},
                mode: "align", sessions: {{}}, timers: {{}}, queue: 0 }};

// A tiny DOM: enough for append/innerHTML-clearing, class toggling, geometry and
// scroll recording. Every node records the listeners put on it so the test can
// fire the real handler instead of calling the handler's body.
const scrolls = [];
const makeNode = (tag = "div") => ({{
  tag, id: "", children: [], textContent: "", innerHTML: "", hidden: false,
  scrollTop: 0, clientHeight: 0, offsetTop: 0, offsetHeight: 0,
  listeners: {{}},
  classList: {{
    _on: new Set(),
    add(c) {{ this._on.add(c); }}, remove(c) {{ this._on.delete(c); }},
    contains(c) {{ return this._on.has(c); }},
    toggle(c, on) {{ (on === undefined ? !this._on.has(c) : on) ? this._on.add(c) : this._on.delete(c); }},
  }},
  setAttribute(k, v) {{ this[k] = v; }},
  getAttribute(k) {{ return this[k]; }},
  append(...kids) {{ for (const k of kids) {{ k.parentNode = this; this.children.push(k); }} }},
  addEventListener(type, fn) {{ (this.listeners[type] ??= []).push(fn); }},
  scrollTo(opts) {{ scrolls.push(opts); this.scrollTop = opts.top; }},
  scrollIntoView() {{}},
}});
const nodes = {{}};
const $ = (id) => (nodes[id] ??= makeNode());
const document = {{
  getElementById: $,
  createElement: (tag) => makeNode(tag),
  querySelectorAll: () => [],
}};
const media = {{ matches: {json.dumps(calm)}, addEventListener() {{}} }};
const matchMedia = () => media;
const fmt = (s) => {{
  const cs = Math.max(Math.round(s * 100), 0);
  return String(Math.floor(cs / 6000)).padStart(2, "0") + ":" +
         String(Math.floor(cs % 6000 / 100)).padStart(2, "0") + "." +
         String(cs % 100).padStart(2, "0");
}};
const player = $("player");
player.currentTime = {at};
// The pane the block builds into; geometry as if ten 30 px lines are laid out.
const pane = $("now");
pane.clientHeight = {VIEW_H};
pane.layout = () => {{
  pane.children.forEach((li, i) => {{ li.offsetTop = i * {LINE_H}; li.offsetHeight = {LINE_H}; }});
}};
{"" if not scrubbed else "pane.scrollTop = 999;"}
"""


def _run(body: str, rows: list[dict] | None = None, **kwargs) -> dict:
    epilogue = """
const out = (await __body__);
process.stdout.write(JSON.stringify({
  out,
  entries: toEntries().map((e) => ({ start: e.start, texts: e.rows.map((r) => r.text) })),
  nowIndex,
  followOn,
  sel: state.sel,
  lines: pane.children.map((li) => ({
    text: li.textContent,
    now: li.classList.contains("now"),
  })),
  hidden: $("nowbox").hidden,
  scrolls,
  pressed: $("now-follow").getAttribute("aria-pressed"),
  label: $("now-follow").textContent,
}));
"""
    code = (_prelude(rows if rows is not None else ROWS, **kwargs)
            + _extract()
            + "\nconst __body__ = (async () => {" + body + "\n})();\n"
            + epilogue)
    result = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_a_romaji_pair_is_one_lyric_line() -> None:
    """Two rows at the same timestamp are one entry, so follow lights them together."""
    out = _run("nowBuild(); pane.layout(); return toEntries().length;")

    assert out["entries"] == [
        {"start": 0.0, "texts": ["待って", "matte"]},
        {"start": 10.0, "texts": ["何でもないから", "nandemonai kara"]},
        {"start": 20.0, "texts": ["僕は僕は"]},
    ]
    # And the pane shows three lines, not five rows.
    assert len(out["lines"]) == 3


def test_the_line_at_its_exact_start_is_the_active_one() -> None:
    """Landing on a timestamp must light *that* line, not the one before it."""
    out = _run("nowBuild(); return nowSync(10.0);")

    assert out["out"] == 1
    assert out["nowIndex"] == 1
    assert [line["now"] for line in out["lines"]] == [False, True, False]


def test_a_moment_before_a_start_still_belongs_to_the_previous_line() -> None:
    out = _run("nowBuild(); return nowSync(9.99);")

    assert out["out"] == 0
    assert [line["now"] for line in out["lines"]] == [True, False, False]


def test_before_the_first_line_nothing_is_highlighted() -> None:
    """An intro is not the first lyric: lighting it there would be a lie."""
    out = _run("nowBuild(); return nowSync(0.5);", rows=[
        {"start": 2.4, "text": "待って", "loose": False},
        {"start": 2.4, "text": "matte", "loose": False},
    ])

    assert out["out"] == -1
    assert [line["now"] for line in out["lines"]] == [False]


def test_following_never_moves_the_edit_selection() -> None:
    """The playhead highlights; it must not steal the cursor you are typing at."""
    out = _run("nowBuild(); nowSync(20.0); return state.sel;", sel=0)

    assert out["sel"] == 0
    assert out["nowIndex"] == 2


def test_scrolling_the_pane_pauses_following() -> None:
    """Your hand on the pane outranks the playhead, or reading back is impossible."""
    body = """
nowBuild();
const handler = pane.listeners.wheel[0];
handler({});
const afterPause = followOn;
const index = nowSync(20.0);
return { afterPause, index };
"""
    out = _run(body)

    assert out["out"]["afterPause"] is False
    assert out["out"]["index"] == -1     # it did not follow while paused
    assert out["pressed"] == "false"
    assert out["label"] == "Follow: off"


def test_rearming_snaps_to_the_line_that_is_playing() -> None:
    """Turning follow back on must catch up, not wait for the next line."""
    body = """
nowBuild();
setFollow(false);
nowRearm();
return { nowIndex, followOn };
"""
    out = _run(body, at=20.0)

    assert out["out"] == {"nowIndex": 2, "followOn": True}
    assert out["pressed"] == "true"


def test_the_pane_scrolls_only_when_the_line_leaves_the_view() -> None:
    """Scrolling on every line makes the pane twitch; jump only when it must."""
    rows = [
        {"start": float(i), "text": f"line {i}", "loose": False} for i in range(30)
    ]
    near = _run("nowBuild(); pane.layout(); nowSync(2.0); return scrolls.length;", rows=rows)
    far = _run("nowBuild(); pane.layout(); nowSync(20.0); return scrolls.length;", rows=rows)

    assert near["out"] == 0, "a line already visible was scrolled into view"
    assert far["out"] == 1


def test_reduced_motion_scrolls_without_smoothing() -> None:
    rows = [
        {"start": float(i), "text": f"line {i}", "loose": False} for i in range(30)
    ]
    calm = _run("nowBuild(); pane.layout(); nowSync(20.0); return scrolls;",
                rows=rows, calm=True)
    moving = _run("nowBuild(); pane.layout(); nowSync(20.0); return scrolls;", rows=rows)

    assert calm["out"][0]["behavior"] == "auto"
    assert moving["out"][0]["behavior"] == "smooth"


def test_add_romaji_has_no_pane() -> None:
    """A job with no audio has no playhead, so a follow pane would be dead weight."""
    out = _run("nowShow(false); return $('nowbox').hidden;")

    assert out["out"] is True


def test_the_pane_has_its_own_scroll_and_does_not_chain_to_the_page() -> None:
    """The whole point of the box: reading it must not move the page behind it."""
    css = PAGE.read_text("utf-8")

    assert ".now {" in css
    block = css.split(".now {", 1)[1].split("}", 1)[0]
    assert "overflow-y: auto" in block
    assert "overscroll-behavior: contain" in block
    assert "max-height" in block


def test_the_pane_is_a_positioned_ancestor_for_offset_top() -> None:
    """`offsetTop` is relative to the nearest positioned ancestor.

    The pane's lines are measured with `offsetTop`, so the pane itself must be
    `position: relative`. Without it, every line reports its distance from the page
    (~1192 px in a real browser), the visibility test always says "out of view", and
    the scroll target is computed a whole screen away from the line it meant to show.
    This is a CSS fact that the node stub cannot see, so it is asserted here.
    """
    css = PAGE.read_text("utf-8")
    block = css.split(".now {", 1)[1].split("}", 1)[0]

    assert "position: relative" in block, (
        "the pane must be a positioned ancestor or `offsetTop` measures from the page"
    )


def _media_block(query: str) -> str:
    """The bodies of every `@media (query)` block, concatenated.

    Brace-counted rather than split on a guessed terminator: these blocks nest
    (`@media` -> rule -> declaration), and a one-line block like
    `@media (...) { .now { ... } }` has no `\n  }` of its own to split on. There
    are two reduced-motion blocks in this page, so all matches count.
    """
    css = PAGE.read_text("utf-8")
    head = f"@media ({query}) {{"
    assert head in css, f"web/index.html has no `@media ({query})` block"
    bodies, at = [], 0
    while (found := css.find(head, at)) != -1:
        start = found + len(head)
        depth, i = 1, start
        while i < len(css) and depth:
            depth += {"{": 1, "}": -1}.get(css[i], 0)
            i += 1
        bodies.append(css[start:i - 1])
        at = i
    return "\n".join(bodies)


def test_the_pane_survives_reduced_transparency() -> None:
    """Glass is an enhancement; the pane is paper, and paper has no blur to lose.

    The pane never takes the material, so the requirement is not "override the
    blur" but "have nothing to override": its fill must be an opaque token in the
    base rule, so reduced transparency changes nothing about it.
    """
    css = PAGE.read_text("utf-8")
    base = css.split(".nowbox {", 1)[1].split("}", 1)[0]

    assert "background: var(--surface)" in base
    assert "rgba(" not in base, "a translucent fill would have to be undone by the a11y strip"
    assert "backdrop-filter" not in base, "the pane is not part of the material"

    # And the a11y strip must not "opaque" it into a different surface than the
    # one its lines were measured against.
    body = _media_block("prefers-reduced-transparency: reduce")
    assert ".nowbox" not in body


def test_the_pane_does_not_dim_lines_when_more_contrast_is_asked_for() -> None:
    """Dimming every un-played line is exactly the wrong trade here."""
    body = _media_block("prefers-contrast: more")

    assert ".now li, .now li .rw { color: var(--text); opacity: 1; }" in body
    assert ".nowbox { border-color: var(--text); }" in body
    # The mark must get stronger, not fade into the rows it just stopped dimming.
    assert ".now li.now" in body


def test_the_follow_toggle_has_a_thumb_sized_target() -> None:
    """A 7px pad on an 11px label is a 25px target — a pointer's, not a thumb's."""
    css = PAGE.read_text("utf-8")
    phone = css.split("@media (max-width: 520px) {", 1)[1].split("\n  }", 1)[0]

    # The toggle may share a rule with the other controls, so assert the
    # declaration, not a whole selector string: a rule mentioning it with 44px is
    # what a thumb gets, wherever it sits in the list.
    rule = next((line for line in phone.splitlines()
                 if "#now-follow" in line and "min-height: 44px" in line), None)
    assert rule is not None, "the follow toggle has no 44px floor on a phone"


def test_reduced_motion_removes_the_smoothing() -> None:
    """`scroll-behavior: smooth` is a vestibular trigger, not a nicety."""
    body = _media_block("prefers-reduced-motion: reduce")

    assert ".now { scroll-behavior: auto; }" in body
