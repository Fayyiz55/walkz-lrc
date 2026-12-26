# ML sidecar protocol

A persistent Python daemon owning three GPU operations (`separate`, `detect_language`, `transcribe`), speaking JSON Lines over
stdio to a Rust process that owns the rest. Citations: `site-packages/…` =
`/home/faiz/project/stt-to-lrc/.venv/lib/python3.12/site-packages/`; a bare `:NN` is the app file named in that paragraph.
Measurements: `.venv/bin/python` on an RTX 3070 (8.59 GB VRAM, CUDA 12.4, torch 2.6.0+cu124, Python 3.12.14) against the stems
in `work/cache/`.

**"Byte-identical `.lrc`" is not achievable as the code stands.** Demucs `shifts=1` still draws a random offset
(`site-packages/demucs/apply.py:245`) that nothing seeds: two runs on one file gave stem RMS 5.0e-5 apart (max 4.0e-4), word
probabilities differing in the 3rd decimal, and word starts moving up to 0.100 s. With `random.seed(7)` the WAV is
byte-identical and all 237 word tuples are exactly equal. Parity is claimable only *per seed*, hence the `seed` field (trap 6).

## 1. Exact call for vocal separation

`separate()` — `src/stt2lrc/transcribe.py:64-109`:

```python
model = get_model("htdemucs")                                    # :79
model.eval(); model.to(device)                                   # :80-82
audio = AudioFile(source).read(streams=0, samplerate=model.samplerate,
                               channels=model.audio_channels)     # :84-90
reference = audio.mean(0)                                        # :91
audio = (audio - reference.mean()) / (reference.std() + 1e-8)     # :92
with torch.no_grad():                                            # :94
    sources = apply_model(model, audio[None], device=device, progress=False,
                          shifts=1, overlap=0.25, split=True)[0]  # :95-97
sources = sources * reference.std() + reference.mean()            # :98
save_audio(sources[model.sources.index("vocals")].cpu(),
           str(workdir / "vocals.wav"), samplerate=model.samplerate)  # :100-102
```

`device` is `"cuda" if torch.cuda.is_available() else "cpu"` (`:81`); `:87-90` repeat/truncate the read to
`model.audio_channels`. `_DEMUCS_ARGS = {"shifts": 1, "overlap": 0.25, "split": True}` (`:42`). `segment` is absent on purpose,
so the model default `39/5` = 7.8 s applies (`site-packages/demucs/htdemucs.py:131`; also the `segment` key in the
`adefossez/HTDemucs` `955717e8.safetensors` metadata). `max_allowed_segment` reports 7.8 and passing 8 raises a shape error
(`:38-41`). `apply_model` — `site-packages/demucs/apply.py:145-153`; `save_audio` — `site-packages/demucs/audio.py:297-304`:

```python
def apply_model(model: tp.Union[BagOfModels, Model], mix: tp.Union[th.Tensor, TensorChunk],
                shifts: int = 1, split: bool = True, overlap: float = 0.25,
                transition_power: float = 1., progress: bool = False, device=None,
                num_workers: int = 0, segment: tp.Optional[float] = None, pool=None,
                lock=None, callback: tp.Optional[tp.Callable[[dict], None]] = None,
                callback_arg: tp.Optional[dict] = None) -> th.Tensor:

def save_audio(wav: torch.Tensor, path: tp.Union[str, Path], samplerate: int,
               bitrate: int = 320, clip: tp.Literal["rescale","clamp","tanh","none"] = 'rescale',
               bits_per_sample: tp.Literal[16, 24, 32] = 16,
               as_float: bool = False, preset: tp.Literal[2,3,4,5,6,7] = 2):
```

`AudioFile.read` runs ffmpeg with `-f f32le`, then `wav.view(-1, channels).t()` → `[C, T]` float32 (`audio.py:106-155`).
`audio[None]` → `[1, C, T]`; `apply_model` unpacks `batch, channels, length = mix.shape` (`apply.py:236`). Output `[1, 4, 2, T]`,
`[0]` → `[4, 2, T]`; sources are `['drums','bass','other','vocals']`, so `index("vocals") == 3`. Measured on 30 s: audio
`(2, 1323000)`, sources `(4, 2, 1323000)`. All four are computed; only stem 3 reaches disk (`:66-69`).

**Output WAV, exactly.** `.wav` → `encode_wav` (`audio.py:315-316`): `audio_format=1` (integer PCM), `bits_per_sample=16`,
little-endian, channels from `wav.shape[0]` (`audio.py:232-260`). Measured: `ch=2 width=2 rate=44100`, 1,323,000 frames / 30.0 s
— **44.1 kHz, 16-bit signed LE PCM, stereo**, the layout `audio.py:92-99` decodes to. Two byte-level details:
`prevent_clip('rescale')` divides by `max(1.01*abs_max, 1)` (`:286-287`), a global gain not a clamp; and `_pcm_bytes` scales by
`2**15-1` = 32767 (`:224`) while `_read_mono` divides by 32768.0 (`transcribe.py:257`). Do not "fix" either. `model.to(device)`
at `:82` is also redundant: `apply_model` calls it (`apply.py:233`) and, for a `BagOfModels`, moves each sub-model on and back
(`:214`, `:218`) — measured, both end `cuda:0`→CPU, so 50 MB of weights sit in host RAM while the bag lives.

## 2. Exact call for language detection

`detect_language()` — `src/stt2lrc/transcribe.py:152-192` — runs on the **vocal stem** (`jobs.py:315`): Whisper on a full mix
hears the backing track and J-pop intros are instrumental (`:7-12`).

**Profile** (`:112-136`) reads the stem with `wave` in **one chunk per second** (`step = max(int(rate),1)`, `setpos`,
`readframes`), sampling **every 4th frame** (`stride = width*channels*4`) and only **channel 0** (`chunk[i:i+width]`), signed LE
— mean |channel-0 sample| at 11.025 kHz, one float per second; duration `frames/rate`. **Sung span** (`:139-149`):
`reference = sorted(profile)[int(n*0.95)] or ordered[-1] or 1.0`; `floor = reference*0.25`; `loud` = indices with
`value >= floor`; `first = loud[0]`, `last = min(loud[-1]+1, duration)`; empty profile or no `loud` → `(0.0, duration)`.
**Windows** (`:171-178`):

```python
span = 30.0
if last - first <= span: windows = [(first, last)]
else:
    count, step = 5, (last - first - span) / 4
    windows = [(first + step*i, first + step*i + span) for i in range(count)]
```

Fixture shape (sung 20→220 of 240 s): `(20,50), (62.5,92.5), (105,135), (147.5,177.5), (190,220)`, `step 42.5`. The first window
starts at `first`, never 0; a sung span under 30 s gives **one** window of length `last-first`. `_read_mono` (`:245-260`) does
`setpos(int(start*rate))`, `readframes(int((end-start)*rate))`, numpy `<i2` → `/32768.0`, channel-mean if stereo; `width != 2` →
`SeparationError("expected 16-bit audio")`. It returns `SAMPLE_RATE if rate else rate` (`:260`), i.e. 44100 regardless, and the
caller discards it (`samples, _ = …`, `:182`). **Per window** (`:185`): `model.detect_language(audio=samples, vad_filter=False)`
— signature `faster_whisper/transcribe.py:1768-1776`:

```python
def detect_language(self, audio=None, features=None, vad_filter: bool = False,
                    vad_parameters=None, language_detection_segments: int = 1,
                    language_detection_threshold: float = 0.5
                    ) -> Tuple[str, float, List[Tuple[str, float]]]:
```

With an `np.ndarray` **there is no resampler on that path**; it truncates and featurises with the extractor's 16 kHz constants
(`:1808-1811`): `audio[: language_detection_segments * n_samples]`, where
`FeatureExtractor(sampling_rate=16000, chunk_length=30)` gives `n_samples=480_000` (`faster_whisper/feature_extractor.py:4-22`).

**So 44.1 kHz samples are classified as 16 kHz.** A 30 s window is 1,323,000 samples but only the first 480,000 are heard:
**10.884 s of audio at 2.756× pitch**. Measured on one window: as the code does it `('jw', 0.5874)`; resampled to 16 kHz
`('ja', 0.9902)`. **Reproduce the mismatch** — resolving it changes the vote, the confidence, whether the 0.8 gate fires, and
the language forced into Whisper, i.e. a different `.lrc`. Through the real path: a 236.8 s song gave `('ja', 0.600)`, another
`('en', 0.3139)`; both under the gate, both fell back to `ja` with a warning. Inside, one segment means one loop pass
(`:1818-1839`): `pad_or_trim` → `encode` → `model.detect_language(encoder_output)[0]`, strip `<|…|>` (`token[2:-2]`), take
the top entry; over 0.5 → break, else the `for/else` majority vote re-picks the same key, so the numbers are identical
either way.

**Aggregation** (`:180-192`): `totals[language].append(probability)` per window;
`if not totals: raise SeparationError("could not read the vocal stem for language detection")`;
`winner = max(totals, key=lambda c: sum(totals[c]))`; return `winner, sum(totals[winner]) / len(totals[winner])`. Vote weight is
the **sum**; a dict `max` tie goes to the **first-inserted** key (verified); the confidence is the **mean of that language's own
probabilities**. `CONFIDENCE_GATE = 0.8` (`:35`) is not applied here — the caller picks
`detected if confidence >= gate else "ja"` and builds
`f"language detected as {detected} at only {confidence:.0%}; used {language}"` (`jobs.py:318-322`); both stay in Rust.
`tests/test_transcribe.py:95-120` pins four `ja`@0.8 + one `en`@0.95 → `('ja', 0.8)`.

## 3. Exact call for transcription

`transcribe.py:204-219` calls
`model.transcribe(str(stem), language=language, beam_size=5, word_timestamps=True, vad_filter=False, condition_on_previous_text=False)`.
`beam_size` is the parameter default (`:200`). Nothing else is passed — no `initial_prompt`, `temperature`, `task`,
`log_progress`, `without_timestamps`, `clip_timestamps`, `hotwords` — so model defaults hold: `without_timestamps=False` on the
non-batched path (`faster_whisper/transcribe.py:776`), `best_of=5`, `patience=1.0`, `temperature=[0.0…1.0]`,
`suppress_tokens=[-1]`, `language_detection_threshold=0.5`.

`audio` is a **path**, so faster-whisper decodes it: `decode_audio(..., sampling_rate=16000)` (`:876-877`), `av`, 16 kHz mono
(`faster_whisper/audio.py:37-46`) — properly resampled, so transcription is immune to the 44.1 kHz trap; only detection is.
`vad_filter=False` is load-bearing (`tests/test_transcribe.py:137-148`: Silero kept 20.7–172.3 s of 237 s and align then refused
a matching file at 39%). `condition_on_previous_text=False` because repeated choruses make the model loop (`:216-218`).

Construction (`transcribe.py:229-242`) is a module-level `_MODELS: dict[str, object]` memo around
`WhisperModel(model_id, device=device, compute_type="float16" if device == "cuda" else "int8")`, where
`device = "cuda" if torch.cuda.is_available() else "cpu"`. Only those two arguments are passed; `num_workers=1` (→ CTranslate2
`inter_threads`, `:695`), `cpu_threads=0`, `device_index=0`, `local_files_only=False` (`:621-634`).

**Fields** — `faster_whisper/transcribe.py:31-59,100-108`:

```python
@dataclass
class Word:      start: float; end: float; word: str; probability: float  # 'word' is 3rd
class Segment:   id, seek, start, end, text, tokens, avg_logprob, compression_ratio,
                 no_speech_prob, words: Optional[List[Word]], temperature
class TranscriptionInfo: language: str; language_probability: float; duration;
                 duration_after_vad; all_language_probs; transcription_options; vad_options
```

The app's `Word(text, start, end, probability)` (`transcribe.py:49-54`) is a **rename** of `word`→`text` plus a **reorder**
(`:220-226`): `word.word.strip()`, `float(...)` times, and `if word.word.strip()` — empty words are **dropped**, so count and
order are not raw model output. `probability=0.0` is only a default.

**The lazy-generator trap.** `transcribe()` returns `Tuple[Iterable[Segment], TranscriptionInfo]` and `generate_segments` is a
generator (`:1103-1110`). `info` is built immediately, but **no decoding has happened**; all GPU work occurs on iteration, which
the app's comprehension forces. So the sidecar must consume `segments` fully — returning `info` alone gives **zero words with no
error**. Measured on 30 s: 0.70 s to get the tuple, 7.12 s to iterate; a fast reply is a bug. `info.language_probability` is
also `1` (int) when `language` was passed (`:965-968`), real only when `language is None`; the app uses its own detector
(`jobs.py:315-318`), so `1.0` is correct here.

## 4. Model identity and load cost

| | value | source |
| --- | --- | --- |
| ASR id | `Systran/faster-whisper-large-v3` | `transcribe.py:34` |
| quantisation | `float16` CUDA / `int8` CPU | `transcribe.py:240` |
| separator | `htdemucs` → `adefossez/HTDemucs` | `demucs/pretrained.py:58-82`, `hf.py:91-105` |
| separator weights | `955717e8.safetensors`, 84,025,440 B | cached blob, verified |
| ASR weights | `model.bin`, 3,087,284,237 B (3.09 GB) | cached blob, verified |
| download | ≈ 3.2 GB | 3.09 GB + 84 MB |
| cache | `~/.cache/huggingface/hub/` | `demucs/hf.py:94`; `faster_whisper/utils.py:91-108` |

Both caches are warm here (`models--Systran--faster-whisper-large-v3`, `models--adefossez--HTDemucs`, 3.0 GB of blobs). **The
`htdemucs` weights are cached locally**, so a cold start needs no network — verified under `HF_HUB_OFFLINE=1` /
`local_files_only=True`. Documented VRAM for large-v3 fp16 beam 5 is **4525 MB** (faster-whisper `METADATA:58-66`; batch 8 6090
MB, int8 2926 MB); measured resident here 3.79 GB.

**Load times** — no log exists in the repo, so these are fresh measurements (cold process, warm cache):
`import demucs.pretrained` 0.02 s; `get_model("htdemucs")` 1.12 s (offline 3.26 s); `WhisperModel(large-v3, cuda, float16)`
10.83 s (offline 8.83 s); **both, cold process, offline: 12.08 s**. On a 236.8 s song: separate 10.6 s, detect 2.7 s, transcribe 17.2 s, 484 words.

**VRAM: the "they do not fit" premise is stale.** `transcribe.py:3-4` claims 8 GB is exceeded, but `:40-41` already records
Demucs at 0.72 GB and says the card "is not the constraint it was assumed to be". Measured, of 8.59 GB: baseline CUDA context
1.15; + Demucs 1.34 (+0.19); separation peak 0.80 (torch reserved); Whisper fp16 4.94; **both resident 5.13–5.17, 3.42 GB
free**; peak with both plus separation under 6 GB.

## 5. Protocol design

**JSON Lines**: one object per line, UTF-8, `\n`, no embedded newlines (`json.dumps(ensure_ascii=False)` + explicit `\n`). **One
request in flight** — Rust serialises with a mutex, since `Engine` is single-worker (`jobs.py:6-11`) and concurrency is what the
serialisation exists to prevent.

```jsonc
{"id": 17, "op": "transcribe", "args": {"stem": "/work/job-x/vocals.wav", "language": "ja"}}
{"id": 17, "ok": true, "result": { ... }}
{"id": 17, "ok": false, "error": {"type": "SeparationError", "message": "the separator produced no vocal stem"}}
{"event": "ready", "protocol": 1, "device": "cuda", "python": "3.12.14"}
{"event": "heartbeat", "t": 1732214400.0, "rss_mb": 2140}
```

`id` is a Rust-chosen increasing `int`, echoed verbatim; a line with `id` is the only kind of response. Unknown `op` →
`"BadRequest"`. Floats go out at Python's shortest round-trip precision, never rounded; `json.dumps` and `serde_json` both
round-trip shortest form, so an unrounded `f64` is bit-identical.

**`separate`** — args `{source: str, workdir: str, seed?: int|null}`. `source` is the **already-decoded** 44.1 kHz/16-bit/stereo
WAV; Rust runs `audio.decode` (`audio.py:86-104`) first. Result
`{stem: str, sample_rate: 44100, channels: 2, frames: int, duration_s: float, bytes: int, sha256: str, device: "cuda"|"cpu", elapsed_ms: int}`,
with `bytes`/`sha256` of the written file (a regression key once `seed` is set).
`SeparationError("the separator produced no vocal stem")` when missing or `<2048` bytes (`:107-108`); the same type for a decode
failure.

**`detect_language`** — args `{stem: str, model_id?: str="Systran/faster-whisper-large-v3"}`. Result
`{language: str, confidence: float, sung_span: {first: float, last: float}, duration_s: float, profile_len: int, windows: [{start, end, language, probability}]}`,
where `language`/`confidence` are exactly `:192`'s tuple. `windows` is diagnostic — Rust must not recompute the aggregation,
which is dict-order-sensitive on ties. Errors: `SeparationError("could not read the vocal stem for language detection")`
(`:189`), `SeparationError("expected 16-bit audio")` (`:256`). The gate is not part of this op.

**`transcribe`** — args `{stem: str, language: str|null, beam_size?: int=5, model_id?: str="Systran/faster-whisper-large-v3"}`.
Result `{words: [{text, start, end, probability}], language: str, language_probability: float, elapsed_ms: int}`. `words` is
already stripped with empties removed, in segment order; `text` is `word.word`; times in seconds; `probability` the
cross-attention word score. Empty `words` is a **successful** reply — the app makes
`JobError("no vocals were transcribed — the track may be instrumental, or the vocal stem is silent")` (`jobs.py:329-333`), a
Rust string.

**Keeping stdout clean.** **tqdm defaults to stderr** — `if file is None: file = sys.stderr` (`tqdm/std.py:968-969`) — covering
`apply_model`'s bar (`progress=False`) and Whisper's (`disable=not log_progress`, `transcribe.py:1151`); those two flags are the
real switches, so don't enable them. **HF prints `Warning: You are sending unauthenticated requests to the HF Hub…` to stderr**
on every `get_model` (verified with one stream captured: stdout empty); set `HF_HUB_DISABLE_PROGRESS_BARS=1`, `HF_HUB_OFFLINE=1`
(`huggingface_hub/constants.py:194,273-275`). **Demucs prints only to stderr** — `fatal()` is `print(*args, file=sys.stderr)`
(`demucs/utils.py:88-91`); the `print()` calls in `demucs/separate.py` are an unimported CLI (verified: `get_model` wrote zero
bytes to stdout). **faster-whisper logs via `logging.getLogger("faster_whisper")`** (`faster_whisper/utils.py:56-58`) →
`lastResort` → stderr; never attach a stdout handler. ffprobe/ffmpeg output is captured (`demucs/audio.py:20-25`). Belt and
braces, because one stray `print()` desynchronises the stream forever: at startup, before importing torch,
`proto = os.fdopen(os.dup(1), "w", buffering=1)`; `os.dup2(2, 1)`; `sys.stdout = sys.stderr`. All protocol writes go to `proto`
+ flush, so even a C-level `printf` lands on stderr.

**Handshake.** After the lazy imports but **before** any model load (Rust sees life within ~1 s):
`{"event":"ready","protocol":1,"device":"cuda","python":"3.12.14","models_cached":{"asr":true,"asr-small":true,"asr-medium":false,"separator":true},"cores":12,"ram_gb":23.4}`. Rust waits
up to 30 s, then sends the first request; loads announce `{"event":"loading","model":"…"}`. Idle `heartbeat` every 15 s; **45 s
of no heartbeat and no response** means a dead child. The heartbeat keeps ticking during a request (inference on a worker
thread), separating a hung GPU call from a hung process.

`models_cached` names one key per Whisper checkpoint, so `stt2lrc setup` can warn that the
one it just recommended is not on disk yet (ADR-023's cold-cache failure). `asr` keeps its
original bare name and means `large-v3`, the pinned default; `asr-small`/`asr-medium` are
the other two checkpoints (`small` is the recommended fast mode; `medium` is accepted
but measured slower than `large-v3`, ADR-062). `cores` and `ram_gb` are the other half
of `setup`'s table (ADR-062).

## 6. Daemon lifecycle

- **Spawn on first use**, not at app start — romaji and read-only views never need the GPU
  (`jobs.py:232-238` branches before touching audio). **Keep warm**: the ASR model is process-lifetime today (`_MODELS`,
  `transcribe.py:229-242`) and worth ~11 s per job.
- **Demucs per call, matching today**: reload then `del sources, audio, model; torch.cuda.empty_cache()`
  (`:103-105`), 1.1–3.3 s, exactly today's VRAM behaviour. Both fit (5.17/8.59 GB), so `STT2LRC_SIDECAR_KEEP_SEPARATOR=1` may
  cache the bag — opt-in.
- **Idle exit after 600 s** with no request: emit `{"event":"bye","reason":"idle"}`, flush, `os._exit(0)`;
  Rust sees clean EOF. Well above the 0.2 s poll in `Engine.wait` (`jobs.py:196-200`).
- **Child death mid-request.** Rust's read returns `Ok(0)`/`Err`; fail the in-flight request as
  `{"type":"SidecarDied"}` and **do not auto-retry** (a wedged GPU call may already have written a stem; a retry doubles VRAM).
  `waitpid`, clear the handle, respawn lazily. Guard: >3 spawns in 120 s → `SidecarUnavailable` + the child's stderr tail.
- **Timeouts** covering the 15-minute input cap (`audio.py:36`): `separate` 900 s, `detect_language` 300 s,
  `transcribe` 900 s (as `Engine.wait`, `jobs.py:193`). On expiry kill the **process group** (`setsid`), `SIGTERM`, 10 s grace,
  `SIGKILL` — Demucs shells out to ffmpeg (`demucs/audio.py:106-155`), which is orphaned otherwise.
- **GPU constraint, as measured.** Both models use 5.17 GB of 8.59, so eviction is not needed and
  serialising one job at a time (`jobs.py:6-11`) stays right. If Rust ever drives a second GPU consumer, `STT2LRC_SIDECAR_EVICT=1`
  frees and reloads Whisper per job at ~11 s.

## 7. Slim venv

Verified by import graph. `transcribe.py` imports **inside** functions (`:70-73`, `:235-236`, `:247`): `torch`, `demucs.apply`,
`demucs.audio`, `demucs.pretrained`, `faster_whisper`, `numpy`, plus stdlib `wave`; nothing from `stt2lrc`. Importing those
roots and checking `sys.modules` left `fastapi`, `pydantic`, `fugashi`, `uvicorn`, `unidic_lite`, `sphn`, `torchaudio`,
`onnxruntime` all absent.

| package | version | why |
| --- | --- | --- |
| `torch` | `2.6.0+cu124` | `apply_model` (`demucs/apply.py:16`) |
| `demucs` | `4.1.0` | `apply_model`, `AudioFile`, `save_audio`, `get_model` |
| `faster-whisper` | `1.2.1` | `WhisperModel`, field names |
| `av` | `>=14,<19` (18.1.0) | `decode_audio` passes `metadata_errors="ignore"` (`faster_whisper/audio.py:46`); av 19 dropped it (`pyproject.toml:10-12`) |
| `numpy` | `2.5.4` | `_read_mono`, feature extractor |

Unavoidable transitives (`METADATA`): `ctranslate2>=4.0` (4.9.0), `huggingface_hub`, `tokenizers<1`, `tqdm`, `pyyaml<7`,
`einops`, `julius>=0.2.3`, `lameenc`, `safetensors`, `filelock`, `fsspec`, `jinja2`, `networkx`, `typing-extensions`, the
`nvidia-*-cu12` wheels, `triton`.

Not needed, present today: `fastapi` 1.9 MB, `pydantic` 3.7 + `pydantic_core` 5.3 MB, `starlette`, `uvicorn`, `python_multipart`;
`fugashi` ~2.2 MB, `unidic_lite` **249 MB**, `pykakasi` 9.5 MB; `torchaudio` 9.5 MB (only `demucs/train.py`, `wav.py`,
`repitch.py`); `sphn` **79 MB** (only `demucs/api.py`, a hard dep → needs `--no-deps`); `onnxruntime` **74 MB** (hard dep,
imported lazily and **only** by Silero, `faster_whisper/vad.py:298-306`); `triton` **440 MB** (not imported by `import torch`,
verified, nor by Demucs — only `torch.compile`); and a whole **CUDA 13** stack nothing uses: `nvidia/cu13` 1.6 GB,
`cuda_toolkit`, `cuda_bindings`, `cuda_pathfinder`, `cuda` 32 MB. torch 2.6+cu124 pins `cu12`, so no installed package requires
the `*-cu13` wheels — ~1.7 GB dead.

**Now 7.6 GB**: `nvidia/` 4.6 GB (1.6 GB of it CUDA 13), `torch` 1.5 GB, `triton` 440 MB, `unidic_lite` 249 MB, `ctranslate2`
147 MB, `av` 103 MB, `sphn` 79 MB, `onnxruntime` 74 MB, `numpy` 60 MB, `sympy` 42 MB, `cuda` 32 MB. **Slim ≈ 5.0 GB** (torch 1.5
+ cu12 nvidia ≈3.0 + ctranslate2 0.15 + av 0.10 + numpy 0.06 + demucs/deps 0.12 + triton 0.44): **saving ≈2.2–2.6 GB (29–34%)**.
Dropping `triton`/`sphn`/`onnxruntime`/`hf_xet` via explicit `--no-deps` → ≈4.4 GB (42%); bind-mounting a system CUDA 12
runtime (`nvidia/cuda:12.4-cudnn9-runtime`) instead of the pip wheels removes another ~3.0 GB → **≈2.4 GB (68%)**.
`README.md:108` says mounting `/models` keeps "the ~1.5 GB of weights"; the 3.09 GB `model.bin` makes that stale — mount
`~/.cache/huggingface`.

## 8. Semantic traps

> **Trap 1 is closed.** ADR-069 resamples and limits detection to Japanese and English. The
> text below and in section 3 describes the original Python app, which still behaves this way.

1. **Detection is fed 44.1 kHz samples as 16 kHz** (`transcribe.py:245-260`;
   `faster_whisper/transcribe.py:1808-1811`): 10.884 s heard at 2.756× pitch, measured `('jw',0.587)` vs `('ja',0.990)` resampled.
   **"Fixing" it changes the vote, the gate and the forced language — a different `.lrc`.**
2. **The five windows must match exactly.** `first`/`last` come from a per-second profile reading channel 0
   every 4th frame (`:112-136`); step is `(last-first-span)/4` (`:177`). One second of drift re-slices all five and can flip a 3-2
   vote. **Never re-derive the span in Rust.**
3. **The vote sums, then averages** (`:191-192`), and a tie goes to the first-inserted key. **Averaging every
   window's probability picks the wrong winner.**
4. **A sung span under 30 s gives one window, not five** (`:172-173`), so a short clip's confidence is one
   sample and the gate fires far more often.
5. **`segments` is a generator: GPU work is on iteration** (`:1103-1110`); measured 0.70 s vs 7.12 s.
   **Forget to iterate and you return `words: []` with `ok: true`, so Rust reports "instrumental" on a good song.**
6. **Separation is not deterministic.** `shifts=1` draws `random.randint(0, max_shift)`
   (`demucs/apply.py:245`) unseeded: RMS 5.0e-5, max 4.0e-4, probabilities in the 3rd decimal, starts up to 0.100 s.
   `random.seed(7)` → byte-identical WAV and equal word tuples. **Carry `seed`, or treat `.lrc` equality as ±1 centisecond.**
7. **Stdout is the protocol and libraries do write to it eventually.** Today tqdm (`tqdm/std.py:968-969`),
   HF's warning (verified) and Demucs' `fatal` (`demucs/utils.py:88-91`) all go to stderr — but one future `print()` desynchronises
   the stream forever. **`dup(1)` to a private fd, `dup2(2,1)`.**
8. **`.strip()` plus dropping empty words changes indices** (`:220-225`). Align maps characters onto this
   stream (`jobs.py:373-376`); stripping *differently* in Rust silently un-anchors lines.
9. **`vad_filter` must stay `False`** (`:215`), and it is the only importer of `onnxruntime`
   (`vad.py:298-306`). On: 172 s of 237 s survived, and +74 MB.
10. **`condition_on_previous_text` must stay `False`** (`:218`), else choruses loop the last line and the
    `.lrc` gains phantom repeats.
11. **`info.language_probability` is `1` when a language is passed**
    (`faster_whisper/transcribe.py:965-968`). **Gate-checking it shows "100 % confident" for every job; the real number is op 2's.**
12. **`<workdir>/vocals.wav` is a fixed filename** (`:101`). **Two concurrent `separate` calls corrupt each
    other's stem — the mutex is correctness.**
13. **Killing the child can orphan ffmpeg** (`demucs/audio.py:106-155`). **SIGKILL on timeout leaks a
    CPU-burning decoder; kill the process group.**
14. **Demucs applies a global gain**: `prevent_clip('rescale')` divides by `max(1.01*abs_max,1)`
    (`audio.py:286-287`). **A "5 %" amplitude difference from a reference model is expected.**
15. **`_read_mono` requires 16-bit** (`:255-256`). **A float or 24-bit stem fails with a decoder-sounding
    message.**
16. **The 15-minute cap lives in `audio.py`** (`MAX_SECONDS`, `:36`, enforced `:72-75`). **Don't re-impose
    or relax it; a 20-minute file must be rejected with the same message.**
17. **Floats must not be rounded in transit.** The writer rounds to centiseconds (`lrc.py:56-61`);
    `jobs.py:125` rounds only for display. **Rounding in the protocol moves line starts.**
18. **An unauthenticated HF call happens on every `get_model`** — a 1–3 s stall plus a stderr line. **Set
    `HF_HUB_OFFLINE=1` once the cache is verified: load drops to 3.26 s and stops phoning home.**

## Recommendation

**Minimum viable sidecar: one package, three ops, no framework.**
`rust/sidecar/stt2lrc_sidecar/{__init__,__main__,protocol,ops}.py`, `pyproject.toml`, and a pinned `requirements.txt`.
`__main__.py` (~80 lines): install the fd-1 guard, emit `ready`, loop over `sys.stdin`, dispatch, write one line to the private
fd. `ops.py` is `transcribe.py:64-260` with imports lifted and `SeparationError` mapped to `error.type`.

```toml
[project]
name = "stt2lrc-sidecar"
requires-python = ">=3.12,<3.13"
dependencies = [
    "torch==2.6.0",            # from https://download.pytorch.org/whl/cu124
    "demucs==4.1.0",
    "faster-whisper==1.2.1",
    "av>=14,<19",              # av 19 dropped metadata_errors=; pyproject.toml:10-12
    "numpy",
]
[project.scripts]
stt2lrc-sidecar = "stt2lrc_sidecar.__main__:main"
```

Install `torch` first from the `cu124` index, then the rest (`README.md:45-48`). Do **not** install `fastapi`, `pydantic`,
`uvicorn`, `fugashi`, `unidic-lite`, `pykakasi`, `torchaudio`, or any `*-cu13` wheel.

```
separate        {source: str, workdir: str, seed?: int|null}
             -> {stem: str, sample_rate: 44100, channels: 2, frames: int,
                 duration_s: float, bytes: int, sha256: str,
                 device: "cuda"|"cpu", elapsed_ms: int}

detect_language {stem: str, model_id?: str="Systran/faster-whisper-large-v3"}
             -> {language: str, confidence: float,
                 sung_span: {first: float, last: float}, duration_s: float,
                 profile_len: int,
                 windows: [{start, end, language, probability}]}

transcribe      {stem: str, language: str|null, beam_size?: int=5,
                 model_id?: str="Systran/faster-whisper-large-v3"}
             -> {words: [{text: str, start: float, end: float,
                          probability: float}],
                 language: str, language_probability: float, elapsed_ms: int}
```

Three things must be true before this is done, none implied by the signatures: a parity test pinning trap 1 (assert the
*unresampled* answer, or the port is quietly "better" and disagrees with every existing file); a golden test with `seed` set over
the whole word stream (trap 6 makes an unseeded one unrunnable); and an integration test that kills the child mid-`transcribe`
and asserts Rust reports `SidecarDied`, reaps the pid and respawns — the 12 s reload is the user-visible cost of getting trap 13
wrong.
