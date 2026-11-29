"""`start()` sends the romaji toggle, and only on the transcribe tab.

The toggle is one line of `FormData` building, and the failure mode is silent: a
page that never sends `romaji` still gets twins and looks perfectly correct with the
box unticked. So the real `start()` is sliced out of `web/index.html` and run under
node, with `fetch` and the page's DOM stubbed, and the multipart body it produces is
read back.

`true`/`false` rather than omitting the field: absent means on, so an unticked box
that sent nothing would be indistinguishable from a ticked one.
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
    """The real `start()`, from its signature to the two `onclick` lines after it."""
    text = PAGE.read_text("utf-8")
    assert "async function start(mode) {" in text, "web/index.html has no `start()`"
    body = text.split("\nasync function start(mode) {", 1)[1]
    return body.split('$("go-t").onclick', 1)[0]


def _run(mode: str, romaji: bool, replace: bool = False) -> dict[str, str]:
    code = f"""
const sent = [];
const state = {{ modal: null, mode: {json.dumps(mode)}, sessions: {{}}, job: null, rows: [],
                sel: -1, timers: {{}}, queue: 0 }};
const files = {{
  transcribe: {{ audio: new File(["ID3"], "song.mp3"), lyrics: null }},
  align: {{ audio: new File(["ID3"], "song.mp3"), lyrics: null }},
  romaji: {{ audio: null, lyrics: new File(["x"], "song.lrc") }},
}};
const KEY = {{ transcribe: "t", align: "a", romaji: "r" }};
const checked = {{ "romaji-t": {json.dumps(romaji)}, "replace-r": {json.dumps(replace)} }};
const fields = {{ "lang-t": "ja", "lang-a": "ja", "lang-r": "ja" }};
const nodes = {{}};
const $ = (id) => (nodes[id] ??= {{
  id, innerHTML: "", value: fields[id] ?? "auto",
  get checked() {{ return checked[id]; }},
  classList: {{ add() {{}}, remove() {{}} }},
}});
const forget = () => {{}};
const placeWork = () => ({{ classList: {{ remove() {{}} }} }});
const openJob = (job) => sent.push({{ opened: job.id, body: lastBody }});
let lastBody = null;
const stopAudio = () => {{}};
const esc = (v) => String(v ?? "");
const fetch = async (url, options) => {{
  lastBody = [...options.body.entries()].map(([k, v]) => [k, typeof v === "string" ? v : v.name]);
  return {{ ok: true, json: async () => ({{ id: "j1" }}) }};
}};
async function start(mode) {{
{_extract()}
(async () => {{
  await start({json.dumps(mode)});
  console.log(JSON.stringify(Object.fromEntries(lastBody)));
}})();
"""
    result = subprocess.run(
        ["node", "--input-type=module", "-e", code],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_an_unticked_box_sends_romaji_false() -> None:
    body = _run("transcribe", romaji=False)
    assert body["romaji"] == "false"
    assert body["mode"] == "transcribe"


def test_a_ticked_box_sends_romaji_true() -> None:
    assert _run("transcribe", romaji=True)["romaji"] == "true"


def test_the_other_tabs_do_not_send_it() -> None:
    # Absent, not "true": align and romaji read a lyric file and the field has no
    # meaning there, so the page stays silent about it.
    assert "romaji" not in _run("align", romaji=False)
    assert "romaji" not in _run("romaji", romaji=False)
    # `replace` is the romaji tab's own boolean, and it still travels.
    assert _run("romaji", romaji=False, replace=True)["replace"] == "true"
