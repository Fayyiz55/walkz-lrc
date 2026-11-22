# Glossary — stt2lrc → Rust

The domain's words, what they mean here, and the name each carries in Rust. Every
unit names the same thing the same way; a new term added by a unit goes here.

Terms marked **exact** are part of the output contract or the recording bar and
must not be renamed on the wire or on disk.

## Modes and stages

| Term | Meaning | Rust |
| --- | --- | --- |
| **Mode** | Which of the three jobs is running. **exact** (`as_dict["mode"]`) | `Mode` (`Transcribe`, `Align`, `Romaji`) |
| `transcribe` | No lyrics: listen to the song and write the lines. | `Mode::Transcribe` |
| `align` | Lyrics supplied, no timing: keep the text, add timestamps. The UI calls it **Time my lyrics**. | `Mode::Align` |
| `romaji` | Lyrics timed, no romaji: insert twins under Japanese lines. No audio. The UI calls it **Add romaji**. | `Mode::Romaji` |
| **Stage** | The pipeline's current step. **exact** (`as_dict["stage"]`, `_STAGE_PROGRESS`) | `Stage` (`Queued`, `Lookup`, `Decoding`, `Separating`, `Detecting`, `Transcribing`, `Aligning`, `Building`, `Done`, `Failed`) |
| **progress** | The integer percent attached to a stage. Fixed per stage, not measured: queued 0, **lookup 3** (this port only), decoding 6, separating 14, detecting 52, transcribing 58, aligning 82, building 92, done 100. **exact** | `Stage::progress() -> u32` |

## The text pipeline

| Term | Meaning | Rust |
| --- | --- | --- |
| **Line** | One rendered lyric line: a time in seconds and its text. The composer's type, round-tripped exactly by the editor. | `lrc::Line { time: f64, text: String }` |
| **compose** | Render lines to `.lrc` text: `[mm:ss.xx]` + text, joined by `\n`, **no trailing newline**. | `lrc::compose` |
| **format_timestamp** | `2.4 → "[00:02.40]"`. Rounds half **up** (`floor(x*100+0.5)`), then carries into seconds and minutes, so `59.999 → [01:00.00]`. | `lrc::format_timestamp` |
| **centisecond** | The output's time unit. Two digits, always zero-padded. | `_centiseconds` → `centiseconds` |
| **fold** | The comparison normalisation: NFKC, katakana→hiragana, lowercase, keep only letters and digits. Identical on both sides of an alignment or the match degrades silently. | `script::fold` |
| **to_hiragana** | Katakana folded to hiragana (the `0x30A1 - 0x3041` offset, plus the half-width block through NFKC). | `script::to_hiragana` |
| **Segment** | A group of words that becomes one line: text, start, end. Built by `lines`, consumed by `jobs`. | `lines::Segment` |
| **group** | Words between two boundaries — a pause ≥ 0.35 s, a sentence-final mark, or the length caps (26 chars / 7 s) after the fact. | `lines::group` |
| **scrap** | A group shorter than `MIN_SECONDS` (0.35 s) — a breath, a trailing particle. Glued onto its neighbour, never emitted alone. | `lines::normalise` |
| **collapse** | Stop a line the model looped from repeating: consecutive identical text collapses past `limit` (1). The survivor's `end` stretches to cover what it absorbed. | `lines::collapse_repeats` |
| **lead_in** | Seconds subtracted from every anchored start so a line appears just before the vocal. Default `-0.2` from `STT2LRC_LEAD_IN`; `-0.2` means "+0.2 s earlier". | `lead_in()` |

## Alignment

| Term | Meaning | Rust |
| --- | --- | --- |
| **Word** | One acoustically timed token from ASR: text, start, end. `probability` exists on the transcribe side only. | `align::Word`, `transcribe::Word` |
| **anchored** | A line whose characters were actually found in the audio at a confidence ≥ `min_confidence` (0.35). Its start came from a word. | `AlignedLine::anchored` |
| **interpolated** | A line that could not be located; its time is shared between its anchored neighbours by character length. The UI marks these amber. | `AlignedLine { anchored: false }` |
| **loose** | The row index of an interpolated line, kept beside `rows` rather than inside `Line`. **exact** (`as_dict["rows"][i]["loose"]`) | `Job::loose: BTreeSet<usize>` |
| **coverage** | Share of the lyric characters found in runs of ≥ 3 exact consecutive matches. Below `min_coverage` (0.4) the file is judged to belong to another recording. | `align::run_coverage` |
| **mapping** | Lyric character index → ASR character index, or `None`. Monotonic by construction. | `Vec<Option<usize>>` |
| **cluster** | A set of matched lyric characters that sit within `LONG_WORD` (1.5 s) of each other in the audio. The densest cluster is the anchor; clusters within `EXTEND` (2.0 s) rejoin. | `align::best_run` |
| **borrowed words** | A line that only re-used its neighbour's words for an anchor. Released back to interpolated: a real line starts on words the previous line did not use. | `align::release_borrowed_words` |
| **gap / sub** | DP costs: exact match 0, substitution 10, gap 12. Substitution is cheaper than two gaps so a different kanji spelling keeps its position. | `GAP`, `SUB` |
| **DP guard** | `MAX_DP_CELLS` = 12,000,000. Above it, block matching replaces the character DP. | `MAX_DP_CELLS` |
| **block fallback** | `SequenceMatcher(None, lyric, asr, autojunk=False)`'s matching blocks, still monotonic. | `align::map_with_blocks` |

## Romaji

| Term | Meaning | Rust |
| --- | --- | --- |
| **romaji twin** | The romaji line under a Japanese line. Shares its partner's timestamp exactly. | — |
| **needs_romaji** | Whether a line gets a twin: it contains kana or kanji. Latin-only lines never do. | `romaji::needs_romaji` |
| **particle** | A `助詞` token; read phonetically, `は → wa`, `へ → e`, never by dictionary reading. | `romaji::to_romaji` |
| **merge** | Whether a token continues the previous word rather than starting one: `助動詞` always; `動詞/非自立`; `助詞/副助詞` after ん; `助詞/接続助詞` テ/デ after a て-form stem. | `romaji::merges` |
| **split_pairs** | Attach a romaji line the file already contains to the line above it, when the text is ≥ 0.72 similar. Prevents a romaji line being timed as if sung. | `romaji::split_pairs` |
| **similarity** | `SequenceMatcher(a, b).ratio()` over letters and digits only, lowercased. | `romaji::similarity` |
| **fill** | Insert a twin under every Japanese line that lacks one. **Idempotent**: filling its own output is byte-identical. An English sheet passes through untouched. | `romaji::fill` |
| **existing twin** | Whether the following line is this line's romaji rather than a lyric of its own: same stamp (±0.005 s), not Japanese, has a letter, and ≥ 0.72 similar. | `romaji::existing_twin` |
| **replace** | With `fill`, rewrite existing twins instead of keeping them as written. | `fill(.., replace: bool)` |

## Jobs, the engine and storage

| Term | Meaning | Rust |
| --- | --- | --- |
| **Engine** | The single-worker job runner with a disk cache of expensive stems. Serialised on purpose: VRAM. | `jobs::Engine` |
| **Job** | One unit of work: source, mode, rows, stage, warnings, note. Serialised to JSON on the wire. | `jobs::Job` |
| **JobError** | A failure worth showing the user verbatim — never swallowed, never wrapped. | `JobError` |
| **plays_audio** | Whether the UI offers a transport. False only for the romaji mode, which has no song. **exact** | `Job::plays_audio()` |
| **export_name** | The `.lrc` filename offered for download: the title's stem + `.lrc`. The romaji mode names it after the lyric file. **exact** | `Job::export_name` |
| **locked** | Whether the sheet may still be edited: true at building and done. **exact** | `Job::locked()` |
| **stem** | The isolated vocal WAV that both expensive stages read. Here it means the *audio stem*, never a filename stem. | — |
| **digest** | The cache key: `sha256(first 1 MB of the upload ‖ its size in decimal bytes)`. **exact** | `jobs::digest` |
| **cache** | `work/cache/<2 hex>/<digest>.wav`. Pruned by mtime to 5 GB. **exact** | `Engine::cache_dir` |
| **staging** | `work/uploads/<12 hex id>/`, holding `audio<suffix>` and `lyrics<suffix>` for one job. **exact** | `api::staging` |

## Audio

| Term | Meaning | Rust |
| --- | --- | --- |
| **probe** | Read stream facts with ffprobe without trusting the extension: duration, sample rate, channels, codec, cover art. | `audio::probe` |
| **decode** | ffmpeg to 44.1 kHz stereo 16-bit WAV, `-map 0:a:0 -vn` so cover art is not carried. | `audio::decode` |
| **preview** | The player's stream. Passes a browser-playable **codec** through untouched; otherwise transcodes to 128 kbps MP3. Chosen by codec, never by container suffix — ALAC inside `.m4a` is the case that broke this. | `audio::preview` |
| **playable codec** | `mp3`, `aac`, `opus`, `vorbis`, `flac`, plus any `pcm_*`. | `PLAYABLE_CODECS` |
| **sung span** | First and last second of the vocal stem that carries real amplitude — a 95th-percentile reference with a 25% floor. Language detection samples inside it. | `transcribe::sung_span` |
| **confidence gate** | 0.8. A detected language below it is reported and then overridden to `ja`, with a warning. | `CONFIDENCE_GATE` |
| **tags** | The artist, title, album and duration a file's own tags carry, read with ffprobe. Empty strings when there are none. Never fails: a file without metadata is a file without a lookup. | `audio::tags` → `Tags` |
| **lyric lookup** | Ask LRCLIB for published lyrics before spending the GPU. Transcribe mode only, server only, `STT2LRC_LRCLIB=off` to disable. Disabled means *no work*: not even the file's tags are read. Fails open: offline, timeout, 404, 429 and a bad body all mean "no match". | `lyrics::Lyrics`, `Engine::looking_up` |
| **synced / plain hit** | A record's timed lines are used as they are (no GPU at all); untimed words are written to a lyric file and timed by the align half. | `lyrics::Found` |
| **lookup window** | ±2 s of the probed duration. A record outside it is a different version and is not a match. | `lyrics::WINDOW` |

## Files and the wire

| Term | Meaning | Rust |
| --- | --- | --- |
| **.lrc** | The product. UTF-8, no BOM, LF, `[mm:ss.xx]`, no metadata tags, no trailing newline. **exact** | — |
| **as_dict** | The JSON shape of a job on the wire and in `--json`. Field names are contract. **exact** | `Job::as_dict` |
| **upload shapes** | The three requests `POST /api/jobs` accepts: audio only → transcribe; audio + lyrics → align; lyrics only → romaji. An explicit `mode` field wins over inference. | `create_job` |
| **staged name** | The upload is stored as `audio.mp3` / `lyrics.txt` but the job is titled from the *uploaded* name. A song called "song" once came back as `audio.lrc`. | — |
