# Rust migration plan: stt-to-lrc (Python)

1 packages, 13 source files (2136 lines), 14 test files, 0 UI files, grouped into 2 units.

| Ready | Caution | Blocked | Keep in source language |
| ---: | ---: | ---: | ---: |
| 0 | 1 | 1 | 0 |

## Start here

No unit is a safe first port yet. See the blocked units and dependencies below.

## Order by package

Packages come after the workspace packages they use. Inside a package, port by wave: a unit's imports are in earlier waves.

### 1. stt2lrc (`.`, portable, 14 test files)

| Wave | Unit | Status | Lines | Readiness | Bridge | Main risks |
| ---: | --- | --- | ---: | ---: | --- | --- |
| 0 | `python/src/stt2lrc/` | blocked | 2083 | 0 | PyO3 | String offsets and slicing (26); Hash iteration order (13) |
| 1 | `tools/` | caution | 53 | 93 | PyO3 | String offsets and slicing (2); Dynamic typing (1) |

## PyPI dependencies

| Package | Units | Rust | Fit | Note |
| --- | ---: | --- | --- | --- |
| `fastapi` | 1 | - | none | Web framework: keep the app in Python. |
| `demucs` | 1 | ? | unknown |  |
| `faster-whisper` | 1 | ? | unknown |  |
| `fugashi` | 1 | ? | unknown |  |
| `torch` | 1 | ? | unknown |  |
| `numpy` | 1 | ndarray | partial | Broadcasting and dtype rules differ; check numerics. |
| `pydantic` | 1 | serde, garde | partial | Validation errors will differ. |

## Blocked

- `python/src/stt2lrc/`: `fastapi` has no Rust equivalent.

## Risk guide

- **String offsets and slicing** (High): JS indexes strings in UTF-16 code units, Rust in UTF-8 bytes. Offsets that cross the boundary must be converted, or non-ASCII text gets wrong ranges silently.
- **Regex features the `regex` crate lacks** (High): Lookaround, backreferences and the `y` flag are not in the `regex` crate. Use `fancy-regex` for those patterns, or rewrite them, and test them on non-ASCII text: `\w`, `\b` and case-insensitive matching differ between engines even where a pattern compiles. JS `/i` without `u` never matches a non-ASCII letter to an ASCII one, Rust `(?i)` does (`ſ` matches `s`, the Kelvin sign `K` matches `k`): write `(?i-u)` or compare with `eq_ignore_ascii_case`.
- **Regexes built at runtime** (High): Patterns come from data or config in JS syntax. Rust regex syntax differs, so user-visible behavior can change. Pin it with tests on real patterns.
- **Dynamic typing** (Medium): Values whose shape is checked at runtime need an explicit Rust enum or `serde_json::Value`.
- **Exceptions** (Low): Thrown errors become `Result`. Errors crossing the bridge must map back to the same JS error shape.
- **Async and promises** (Medium): Promises become futures. Bridge with napi-rs `async fn` or `wasm-bindgen-futures`, or keep the async shell in JS and port the sync core.
- **Generators** (Medium): Lazy generators become iterators, or return a collected Vec across the bridge.
- **Class inheritance** (Medium): Class hierarchies become traits plus composition; `instanceof` checks become enums.
- **Number semantics** (Low): JS numbers are f64; bitwise ops truncate to i32; parseInt is lenient. Pick Rust integer types deliberately. Printing differs: `${n}` gives `1e+21`, `1e-7` and `0` for -0 where Rust's `{}` does not, so use `js::number_to_string`. `Math.round` rounds halves up (-2.5 gives -2), Rust's `round` away from zero: use `js::math_round`. `toFixed` rounds exact halves up ((2.5).toFixed(0) is "3"), Rust's `{:.0}` to even.
- **Integer width and overflow** (Medium): Python ints never overflow; C, Go and Java ints wrap or are undefined on overflow. Pick i64, i128 or a bignum crate deliberately, and use wrapping_* where the source wraps.
- **Division and modulo** (Medium): Python `//` and `%` floor toward negative infinity; Rust `/` and `%` truncate: use `div_euclid`/`rem_euclid` or explicit floor math. C division by zero is undefined.
- **Hash iteration order** (High): Set and map iteration order comes from the source language's hash function. A port cannot reproduce it: sort before output, or make the order part of the contract.
- **Concurrency** (Medium): Threads, goroutines and locks need a design in Rust (channels, Send/Sync), not a line-by-line translation; keep concurrency in the caller where possible.

## Whole app

Shape: **server**.

| Entry point | Kind | Found from |
| --- | --- | --- |
| stt2lrc: `stt2lrc.cli:main` | cli | pyproject.toml scripts |
| `python/src/stt2lrc/api.py` | server | `FastAPI(` at python/src/stt2lrc/api.py:19 |
| `python/src/stt2lrc/cli.py` | cli | `if __name__ == "__main__"` at python/src/stt2lrc/cli.py:171 |
| `tools/eval.py` | cli | `if __name__ == "__main__"` at tools/eval.py:71 |

### Every dependency

| Dependency | Declared | Used by | Rust | Fit | Note |
| --- | --- | --- | --- | --- | --- |
| `fastapi` | no | 1 | - | none | Web framework: keep the app in Python. |
| `demucs` | no | 1 | ? | unknown |  |
| `faster-whisper` | no | 1 | ? | unknown |  |
| `fugashi` | yes | 1 | ? | unknown |  |
| `torch` | no | 1 | ? | unknown |  |
| `unidic-lite` | yes | 0 | ? | unknown |  |
| `numpy` | no | 1 | ndarray | partial | Broadcasting and dtype rules differ; check numerics. |
| `pydantic` | no | 1 | serde, garde | partial | Validation errors will differ. |
| `av` | yes | 0 | ffmpeg-next | partial | Binds the C libraries. For pure Rust, remade-ffmpeg covers a subset of codecs (and has an ffmpeg-compatible CLI): check its codec table. |

### Pieces, in port order

- wave 0: `python/src/stt2lrc/` (2083 lines)
- wave 1: `tools/` (53 lines)

### Decisions for the user

**D1** (shape): The app is a server, entered through stt2lrc (stt2lrc.cli:main), python/src/stt2lrc/api.py, python/src/stt2lrc/cli.py, tools/eval.py. Port every entry point, in that shape?

> Yes: an axum front door (`app front-door`) takes the server over first

**D2** (blocked python/src/stt2lrc/): python/src/stt2lrc/ is blocked: `fastapi` has no Rust equivalent. Rework that part in Rust, or keep the unit outside?

> Research the blocker first; then port it with the piece that uses it

**D3** (dependency fastapi): No crate does what fastapi does (used by 1 unit; Web framework: keep the app in Python). Reimplement what the app uses, or drop the feature?

> Reimplement only the part the app uses, proved by its recorded cases

**D4** (dependency demucs): Which crate replaces demucs (used by 1 unit)?

> Research it against primary sources into rust/research/demucs.md before porting what uses it

**D5** (dependency faster-whisper): Which crate replaces faster-whisper (used by 1 unit)?

> Research it against primary sources into rust/research/faster-whisper.md before porting what uses it

**D6** (dependency fugashi): Which crate replaces fugashi (used by 1 unit)?

> Research it against primary sources into rust/research/fugashi.md before porting what uses it

**D7** (dependency torch): Which crate replaces torch (used by 1 unit)?

> Research it against primary sources into rust/research/torch.md before porting what uses it

**D8** (dependency unidic-lite): Which crate replaces unidic-lite (declared, no unit imports it)?

> Research it against primary sources into rust/research/unidic-lite.md before porting what uses it

**D9** (dependency numpy): numpy maps to ndarray only in part (used by 1 unit; Broadcasting and dtype rules differ; check numerics). Use it?

> Use ndarray, and record cases for the behavior it does not cover

**D10** (dependency pydantic): pydantic maps to serde, garde only in part (used by 1 unit; Validation errors will differ). Use it?

> Use serde, garde, and record cases for the behavior it does not cover

**D11** (dependency av): av maps to ffmpeg-next only in part (declared, no unit imports it; Binds the C libraries. For pure Rust, remade-ffmpeg covers a subset of codecs (and has an ffmpeg-compatible CLI): check its codec table). Use it?

> Use ffmpeg-next, and record cases for the behavior it does not cover

