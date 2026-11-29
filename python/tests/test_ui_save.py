"""The autosave, run against the real page source.

Two things about `save()` are easy to break and invisible in Python: it must send
each row's `loose` mark (or the server drops the highlight on the next save), and
it must send nothing at all while the sheet is still being built (the server
answers 409, and a request would only be a way to discover that).

So the marked `save:` block in `web/index.html` is extracted verbatim and run under
node with `fetch`, the timers and `state` stubbed. The test fails if the real
handler regresses, not a copy of it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "web" / "index.html"
BLOCK = "save:start", "save:end"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def _extract() -> str:
    text = PAGE.read_text("utf-8")
    start, end = BLOCK
    body = text.split(start, 1)[1].split(end, 1)[0]
    body = body.split("\n", 1)[1]  # drop the rest of the start marker's own line
    # The end marker leaves the `// ` that precedes it on its line; code appended
    # after that would be commented out, and the test would silently pass.
    return body.rsplit("\n//", 1)[0]


def _saved(job: dict | None, rows: list[dict]) -> list[dict]:
    """Call the real `save()` and describe every request it made."""
    prelude = f"""
const state = {{ job: {json.dumps(job)}, rows: {json.dumps(rows)}, sel: 0 }};
const sent = [];
// The save is debounced by 400 ms; run the callback at once so the test does not
// wait, and hand its promise back so the epilogue can await the work inside it.
globalThis.setTimeout = (fn) => fn();
globalThis.clearTimeout = () => {{}};
// The `save:` block also defines the real `loadPreview`, and it returns early when
// the preview pane is hidden — so the stub has to say the pane is open, or the
// test would pass without ever reaching the reload.
let previewLoads = 0;
const $ = (id) => ({{ hidden: false, textContent: "" }});
async function fetch(url, options) {{
  if (url.endsWith("/lrc")) previewLoads += 1;
  sent.push({{ url, method: options?.method ?? "GET",
               body: options?.body ? JSON.parse(options.body) : null }});
  return {{ ok: true, text: async () => "", json: async () => ({{}}) }};
}}
"""
    epilogue = """
(async () => {
  save();
  // `saveTimer` holds the promise the timer stub returned; awaiting it is what
  // makes the fetch and the preview reload count.
  await saveTimer;
  process.stdout.write(JSON.stringify({ sent, previewLoads }));
})();
"""
    code = prelude + _extract() + epilogue
    result = subprocess.run(
        ["node", "-e", code], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


DONE = {"id": "job1", "stage": "done"}


def test_a_save_carries_the_loose_mark() -> None:
    """The server rebuilds the highlight from these flags; dropping one clears it."""
    rows = [
        {"start": 1.0, "text": "待って", "loose": True},
        {"start": 2.0, "text": "matte", "loose": False},
    ]
    out = _saved(DONE, rows)
    puts = [request for request in out["sent"] if request["method"] == "PUT"]
    assert len(puts) == 1
    assert puts[0]["url"] == "/api/jobs/job1/rows"
    assert puts[0]["body"]["rows"] == [
        {"start": 1.0, "text": "待って", "loose": True},
        {"start": 2.0, "text": "matte", "loose": False},
    ]


def test_a_save_of_a_finished_sheet_still_refreshes_the_preview() -> None:
    out = _saved(DONE, [{"start": 1.0, "text": "a", "loose": False}])
    assert out["previewLoads"] == 1


@pytest.mark.parametrize("stage", ["queued", "transcribing", "building", "failed"])
def test_a_sheet_that_is_not_done_is_not_saved(stage: str) -> None:
    """A 409 is the server telling us what the page should have known already."""
    out = _saved({"id": "job1", "stage": stage}, [{"start": 1.0, "text": "a"}])
    assert out["sent"] == [], f"a {stage} sheet sent a save"
    assert out["previewLoads"] == 0


def test_a_save_with_no_job_at_all_is_a_no_op() -> None:
    out = _saved(None, [])
    assert out["sent"] == []
