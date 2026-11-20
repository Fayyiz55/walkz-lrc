# align DP and difflib semantics

What a Rust port must reproduce, byte for byte, to keep `.lrc` output identical to
`src/stt2lrc/align.py`. Two subsystems decide every timestamp: the numpy DP at
`align.py:399-448` and the `difflib` fallback at `align.py:447`.

Sources: `/usr/lib/python3.14/difflib.py` (CPython 3.14.4; unchanged vs 3.12 on these
paths); project venv **CPython 3.12.14**, `unicodedata` **15.0.0**, **numpy 2.5.4**;
registry sources `difflib` 0.4.0, `similar` 3.2.1, `strsim` 0.11.1,
`unicode-normalization` 0.1.26. "Verified" claims were differential harnesses against
both implementations.

## 1. `difflib.SequenceMatcher`: algorithm, autojunk, tie-break

Gestalt pattern matching, not LCS. `difflib.py:44-56`: "The basic idea is to find the
longest contiguous matching subsequence that contains no 'junk' elements (R-O doesn't
address junk). The same idea is then applied recursively to the pieces of the sequences
to the left and to the right of the matching subsequence. This does not yield minimal
edit sequences".

`align.py:447` passes `difflib.SequenceMatcher(None, lyric, asr, autojunk=False)`:
`isjunk=None`, so `bjunk` is empty and the junk-extension loops are inert. Verified: a
copy with both `not isbjunk(...)` loops short-circuited still matched CPython 1200/1200.
A port may drop them **when `isjunk` is `None`**; `romaji.py:217` uses defaults.

### autojunk

`difflib.py:297-302`:

```python
        if self.autojunk and n >= 200:
            ntest = n // 100 + 1
            for elt, idxs in b2j.items():
                if len(idxs) > ntest:
                    popular.add(elt)
            for elt in popular: # ditto; as fast for 1% deletion
                del b2j[elt]
```

1. `n` is `len(b)`, the **second** sequence — `asr` at `align.py:447`, `right` at
   `romaji.py:217`. Swapping arguments changes whether autojunk fires.
2. Threshold `len(idxs) > ntest` is strict, with `ntest = n // 100 + 1`.
3. Popular elements are **deleted from `b2j`**, not marked, so `find_longest_match`
   cannot start a block at them, though extension loops may still absorb them.

`autojunk=False` skips the block entirely. **This bites in production**, not just in
theory — for a supplied romaji line ≥200 chars, `ntest` is 3 or less and nearly every
Latin letter exceeds it, emptying `b2j`. Verified:

```
n= 150 ntest= 2 | autojunk=True 0.9533 -> attaches=True  | autojunk=False 0.9533 -> attaches=True
n= 200 ntest= 3 | autojunk=True 0.3900 -> attaches=False | autojunk=False 0.9550 -> attaches=True
n= 260 ntest= 3 | autojunk=True 0.0538 -> attaches=False | autojunk=False 0.9538 -> attaches=True
n= 400 ntest= 5 | autojunk=True 0.0075 -> attaches=False | autojunk=False 0.9550 -> attaches=True
```

Python then declines to pair the romaji line and `jobs.py:370-395` emits it as its own
timed line; 398/400 threshold flips at 0.72 once lines exceed 200 chars.

### Tie-break

`difflib.py:368,386`:

```python
        besti, bestj, bestsize = alo, blo, 0
                if k > bestsize:
                    besti, bestj, bestsize = i-k+1, j-k+1, k
```

`>` is strict, so the **first** maximal block wins. `difflib.py:325-331`: "of all
maximal matching blocks, return one that starts earliest in a, and of all those maximal
matching blocks that start earliest in a, return the one that starts earliest in b."
`>=` shifts every downstream index.

### `get_matching_blocks` order

`difflib.py:452-464`: `queue.pop()` is LIFO and the left fragment is pushed before the
right, so the right is processed first — immaterial, since `matching_blocks.sort()`
follows. Adjacent blocks collapse (`difflib.py:467-479`) and a dummy
`non_adjacent.append( (la, lb, 0) )` (`difflib.py:488`) is appended; hence the trailing
`size == 0`, which is why `align.py:449` needs no guard.

### Rust crates

- **`difflib` 0.4.0** — a direct port with the popularity filter **inverted**
  (`src/sequencematcher.rs`):
  ```rust
        if len >= 200 {
            let test_len = (len as f32 / 100.0).floor() as usize + 1;
            second_sequence_elements = second_sequence_elements
                .into_iter()
                .filter(|&(_, ref indexes)| indexes.len() > test_len)
                .collect();
        }
  ```
  CPython *deletes* `len > ntest`; this *keeps only* those. No `autojunk` switch.
  Verified: `a="q"*24`, `b` 424 chars with 24 `q`s — CPython `autojunk=True` returns
  `[(24,424,0)]`, the crate `[(0,240,24),(24,424,0)]`. **Unusable.**
- **`similar` 3.2.1** — `algorithms/mod.rs`: Myers default, plus Patience, Histogram,
  Hunt, Lcs — shortest edit script or unique-token anchors, none gestalt. Verified:
  only **185/400 (46.2%)** block agreement for Myers, 43.8% Patience, 40.0% Lcs. E.g.
  `a="cddebebbba"`, `b="cbbee"`: CPython `[(0,0,1),(4,2,2),(10,5,0)]`, Myers
  `[(0,0,1),(6,1,2),(10,5,0)]`.
- **`strsim` 0.11.1** — `hamming`, `jaro`, `jaro_winkler`, `levenshtein`,
  `normalized_levenshtein`, `osa_distance`, `damerau_levenshtein`, `sorensen_dice`.
  No gestalt, no blocks API.

No crate reproduces the opcodes; a hand transcription is required.

## 2. `ratio()`

`difflib.py:619-620` and `difflib.py:39-42`:

```python
        matches = sum(triple[-1] for triple in self.get_matching_blocks())
        return _calculate_ratio(matches, len(self.a) + len(self.b))
...
def _calculate_ratio(matches, length):
    if length:
        return 2.0 * matches / length
    return 1.0
```

IEEE-754 **double**, `1.0` when both are empty. `matches` sums *all* triples including
the zero sentinel, i.e. matched characters. No rounding; "float in [0,1]" is descriptive.
Preserve operation order: `2.0 * m as f64 / l as f64`, not `2.0 * (m as f64 / l as f64)`
— they can differ in the last bit.

`align.py` never calls `ratio()`; it is load-bearing only at `romaji.py:217`. The crate
returns `f32` (`src/utils.rs`); over 800 pairs 740 differed, worst delta `1.45e-8`, no
0.72 flips — a latent one-bit bug against `>= threshold` (`romaji.py:239`), not active.

## 3. `np.minimum.accumulate`

`align.py:420` — `running = np.minimum.accumulate(shifted)`, no `axis`. The numpy 2.5.4
docstring gives literal semantics:

```
  r = np.empty(len(A))
  t = op.identity        # op = the ufunc being applied to A's  elements
  for i in range(len(A)):
    t = op(t, A[i])
    r[i] = t
  return r
```

with "For a multi-dimensional array, accumulate is applied along only one axis (axis
zero by default)". So for the 1-D `shifted`: **inclusive, left-to-right running
minimum**; output `i` includes input `i`. Verified `[5,3,9,1]` → `[5,3,3,1]` — not a
sliding window, no `min` filter. Rust: `shifted.iter().scan(i32::MAX, |a, &v| { *a =
(*a).min(v); Some(*a) })`. The running minimum is monotone non-increasing, which makes
`running < shifted` (`align.py:423`) mean "is there a better start to my left".

## 4. `np.where` dtype promotion and overflow

`align.py:416`: `previous[:-1] + np.where(code == ord(asr[i-1]), 0, SUB).astype(np.int32)`.
The `np.where` docstring fixes only semantics ("elements from `x` where `condition` is
True, and elements from `y` elsewhere") — the dtype comes from NEP 50 weak-scalar
promotion. Verified here: `np.where(mask, 0, 10).dtype` is **`int64`**, which
`.astype(np.int32)` narrows. The cast is load-bearing: without it `np.concatenate`
(`align.py:425`) would mix widths.

Measured dtypes (verified): `arange*GAP` int32; `where` int64 → `.astype` int32;
`prev[:-1]+astype` int32; `prev[1:]+GAP` int32; `columns*GAP` int32; `trace` int8 — the
same reason `align.py:422` needs `.astype(np.int8)` before `align.py:423` writes `2`.

### Overflow reachability

`_map_chars` (`align.py:391`) enters the DP only when
`len(asr) * len(lyric) <= MAX_DP_CELLS` with `MAX_DP_CELLS = 12_000_000`
(`align.py:36`). Worst-case cost is `(n + m) * GAP`; under the guard that is
`(12_000_000 + 1) * 12 = 144_000_012`, fitting `i32` (`2_147_483_647`) with ~14×
headroom (observed max `|value|` 3516 over 60 random pairs). Safe **only because of the
guard**; removing it mandates `i64`.

So: `i32` costs, `i8` (or `#[repr(u8)]` enum) trace, no floats. A Rust transcription
with `i32`/`i8` reproduced numpy **exactly** — `mapping` and the whole flattened
`trace` — on 3000/3000 random cases, including non-ASCII and half-width input.

## 5. `//` and `%` on negatives

From *Built-in Types* (docs.python.org/3/library/stdtypes, numeric types): `x // y` is
the "floored quotient of x and y", `x % y` the "remainder of x / y", `divmod(x, y)`
"the pair (x // y, x % y)"; and "The result is always rounded towards minus infinity:
`1//2` is 0, `(-1)//2` is -1, `1//(-2)` is -1, and `(-1)//(-2)` is 0." Python `%`
takes the **sign of the divisor**; Rust `/` truncates toward zero and `%` takes the
sign of the dividend.

Every occurrence on a `.lrc` path:

| Site | Expression | Operands | Safe? |
| --- | --- | --- | --- |
| `lrc.py:62` | `divmod(_centiseconds(seconds), 6000)` | `max(cs, 0)` ⇒ ≥ 0 | yes |
| `lrc.py:63` | `divmod(rest, 100)` | `rest` ∈ `[0, 6000)` | yes |
| `lines.py:159` | `len(group) // 2` | non-negative | yes |
| `api.py:54`, `audio.py:74` | `MAX_UPLOAD // 1_000_000`, `MAX_SECONDS // 60` | constants | yes |

No binary `%` exists in any module, and those are the only binary `//`. Rust's operators
are byte-equivalent — **only** because `_centiseconds` clamps at `lrc.py:57`
(`return max(cs, 0)`). Verified: `format_timestamp(-1.0)` → `[00:00.00]` and
`format_timestamp(1e9)` → `[16666666:40]` in both readings, since the clamp precedes
`divmod`. The trap is a port that "simplifies" `divmod` and drops the clamp.

## 6. Character indexing and NFKC

`align.py` indexes by **code point**: `np.frombuffer(lyric.encode("utf-32-le"),
dtype=np.uint32)` (`align.py:408`) is one `uint32` per scalar, `ord(asr[i-1])`
(`align.py:416`) is a scalar, and `len(...)` at `align.py:391` counts scalars. Verified
`len("a\U00020000b") == 3` with UTF-8 length 6.

A Rust `&str` is bytes, so both `len()` and `[]` would be wrong twice: `n*m` inflates
past the guard (switching DP → `difflib`, a different algorithm) and `lyric[j]` would be
`u8`. Own `Vec<char>` (or `Vec<u32>`) and map `ord()` to `c as u32`. `fold()` retains
non-ASCII alphanumerics (`ー`, `々`, CJK, astral ideographs), so this is not ASCII-only.

`script.py:54-57` folds as `to_hiragana(NFKC(text))` → `.lower()` → `.isalnum()`.
Rust equivalents:

- **NFKC** — `unicode-normalization` 0.1.26 `s.nfkc()`. Verified equal on the forms
  that matter: `ﾊﾞﾗｰﾄﾞ`→`バラード`, `ＡＢＣ１２３`→`ABC123`, `㍿`→`株式会社`,
  `ｶﾞ`→`ガ`, `①`→`1`, `㌔`→`キロ`.
- **Katakana→hiragana** — `script.py:22` is `_KATAKANA_TO_HIRAGANA = 0x30A1 - 0x3041`,
  a fixed `-0x60` over `range(0x30A1, 0x30F7)`. Pure arithmetic; copy verbatim. It runs
  *after* NFKC, so half-width kana is already normalised. **Lowercase**:
  `str::to_lowercase` matched CPython on every probe (`İ`→`i`+U+0307, `ẞ`→`ß`,
  `Σ`→`σ`, and the context-sensitive final sigma in `ΣΣ`).

### The Unicode version gap is the largest correctness risk

`fold` uses `str.isalnum()`, i.e. CPython 3.12's **Unicode 15.0.0** tables. Rust's
`char::is_alphanumeric` uses the compiler's embedded tables — `char::UNICODE_VERSION`
reports **17.0.0** on this toolchain — and `unicode-normalization` 0.1.26 ships
`UNICODE_VERSION = (18, 0, 0)` (`src/tables.rs:18`). Neither pins to 15.0.0.

Verified, exhaustive over all 1,112,064 scalar values on the full `fold` pipeline:

```
total fold divergences: 11252 of 1112064
  Rust keeps but Python drops: 11194      Python keeps but Rust drops: 0
  Both keep, different result: 58
  ASCII 0020-007E 0 | Latin-1/Ext 00A0-024F 0 | Hiragana 3040-309F 0
  Katakana 30A0-30FF 0 | CJK 4E00-9FFF 0 | Halfwidth FF00-FFEF 0
  Compat 3000-303F 0 | Astral math 1D400-1D7FF 1 (U+1D6A6)
```

All divergences sit **outside** the Latin/Japanese/CJK/Halfwidth blocks: combining
marks newer Unicode reclassifies (U+0345, U+0363-036F, Devanagari, Arabic, Hebrew
points, Tibetan), plus 58 precomposed forms where older NFKC yields one character and
newer NFKC base+mark (U+0E33, U+0F43, U+FB1D, U+FD3C). Safe for a Japanese or English
sheet, **not** safe in general. Not fixable by crate choice; needs a pinned Unicode
15.0.0 table or an accepted divergence. No registry crate pinning `is_alphanumeric` to
15.0.0 was found — unverified rather than disproven.

`romaji.py:213-214` uses `re.sub(r"[^a-z0-9]", "", ...)`, which under Python 3 `str` is
*not* ASCII-only. It feeds only `similarity`, and a Rust `&str` regex behaves the same
for non-ASCII, so this one is naturally faithful.

## 7. `round(x, 2)` vs `math.floor(x*100 + 0.5)`

`lrc.py:52-57`:

```python
def _centiseconds(seconds: float) -> int:
    """Round to the nearest centisecond, half away from zero, clamped at zero."""
    if not math.isfinite(seconds):
        raise ValueError(f"timestamp is not finite: {seconds!r}")
    cs = math.floor(seconds * 100.0 + 0.5)
    return max(cs, 0)
```

The docstring says "half away from zero"; the code is **half up toward +∞**, identical
on the non-negative domain reached here. `math.floor` is documented as "the greatest
Integral <= x". Verified `59.995 → 6000`, `1.005 → 100`, `0.005 → 1`, `2.675 → 268` —
all `floor(x*100 + 0.5)` on the exact binary value, several differing from `round(x, 2)`.

`round(fit.confidence, 3)` (`align.py:179`), `round(coverage, 4)` (`align.py:188`),
`round(row.time, 2)` (`jobs.py:138`) and `:.0%` (`align.py:155`) use **round-half-to-
even on the true binary value**: "values are rounded to the closest multiple of 10 to
the power minus ndigits; if two multiples are equally close, rounding is done toward
the even choice", with the documented warning that "`round(2.675, 2)` gives `2.67`".

Only the first rule is on the `.lrc` path — `format_timestamp` is the sole producer of
bracketed times, and `compose` (`lrc.py:78-89`) concatenates
`f"{minutes:02d}:{whole:02d}.{centis:02d}"`. A byte-identical port therefore needs:

1. `_centiseconds` as `(seconds * 100.0 + 0.5).floor() as i64`, then `.max(0)`, in
   `f64`, with the `isfinite` guard first.
2. For JSON/warning fields, `format!("{:.N}")` is acceptable: verified
   `float(format!("{:.N}")) == round(x, N)` in **500,054/500,054** cases over
   magnitudes `1e-4..1e4` at 2/3/4 digits, and `{:.3}`/`{:.4}`/`{:.0}%` string output
   matched Python's `format()` with **0** mismatches in 200,000 samples each.

Do **not** cast with `as i64` before the `+0.5`; `as` truncates toward zero and
saturates (`1e300 as i64` → `i64::MAX`) where Python yields a bignum. `format_timestamp(1e18)`
therefore diverges — impossible from the aligner, hence documented, not fixed.

## 8. Numbered semantic traps, by likelihood of silently changing the `.lrc`

1. **`autojunk=True` at `romaji.py:217`** — not a default to "clean up". Past 200
   chars, `ntest = n//100 + 1` purges essentially every Latin letter, collapsing
   `ratio()` from ~0.95 to ~0.05; Python declines to pair and `jobs.py:370-395` emits
   the romaji line separately. 398/400 threshold flips at 0.72.
2. **`i32` DP costs without the `MAX_DP_CELLS` guard** — costs are bounded only by
   `(n+m)*GAP`; `144_000_012` under the guard (fits, 14× headroom), unbounded without.
   Widening to `i64` is harmless; keeping `i32` and dropping the guard wraps silently.
3. **Byte indexing instead of code-point indexing** — byte lengths inflate `n*m`,
   pushing inputs across the guard and switching DP → `difflib`. Reachable with astral
   characters (`len("𠀀") == 1` in Python, 4 in UTF-8).
4. **Tie-break flipped to `>=`** — picks the last maximal block, shifting every mapped
   index after it.
5. **`is_alphanumeric` Unicode tables** — Rust 17.0.0, crate 18.0.0, CPython 15.0.0;
   11,252 scalars fold differently, all outside reachable blocks; not fixable by crate.
6. **`j - 1` underflow in `find_longest_match`** — `j2lenget(j-1, 0)` is reached only
   when `j > 0`; a naive `usize` transcription panics or wraps at `j == 0` — the bug I
   actually hit.
7. **Narrowing `/` and `%` in `divmod`** — safe only while `_centiseconds` clamps with
   `max(cs, 0)` (`lrc.py:57`); any future negative operand diverges.
8. **`f32` for `ratio()`** — worst measured delta `1.45e-8`, no flips in 800 samples at
   0.72; latent against `>= threshold`. Use `f64`.
9. **Running the junk-extension loops** — provably inert when `isjunk is None`
   (1200/1200), and only then.
10. **Float association in `_fill`** — `span * weight / total` (`align.py:492`) must
    keep that grouping; `span * (weight / total)` can flip a `[mm:ss.cc]` centisecond.

## Recommendation

1. **Do not use the `difflib` crate** — inverted popularity filter, no `autojunk`
   switch, `f32` ratio. Hand-transcribe `find_longest_match` and `get_matching_blocks`
   from `difflib.py:305-490`: strict `>` tie-break, LIFO queue, sort-then-collapse,
   trailing `(la, lb, 0)`, and an `autojunk: bool` implementing `difflib.py:297-302`
   exactly.
2. **Keep the two call sites distinct**: `autojunk(false)` for `align.py:447`,
   `autojunk(true)` for `romaji.py:217`. Do not unify them.
3. **Do not use `similar` or `strsim`** for either site: neither implements gestalt
   pattern matching (46.2% / 43.8% / 40.0% block agreement), and `strsim` exposes no
   blocks at all.
4. **DP types `i32` costs, `i8` trace** (or a `#[repr(u8)]` enum), keeping
   `MAX_DP_CELLS = 12_000_000` and the `<=` at `align.py:391`. No floats.
5. **Operate on `Vec<char>`** for both streams, `ord()` via `c as u32`; write the
   `np.where` cost as `if lyric[j] == asr[i-1] { 0 } else { 10 }` and the accumulate as
   a left-to-right inclusive running minimum.
6. **`unicode-normalization` 0.1.26 for NFKC**, `char::to_lowercase` for case, and copy
   `script.py:22`'s `-0x60` shift verbatim. Accept and document the Unicode-version
   divergence (11,252 scalars, all outside Latin/Japanese/CJK/Halfwidth).
7. **`_centiseconds` → `(seconds * 100.0 + 0.5).floor()`, then `.max(0)`**, guard
   first. Use `format!("{:.N}")` only for JSON/warning fields, never for timestamps.
8. **Land the probes as tests**: a golden-corpus differential asserting the full
   flattened `trace` and `mapping` against the numpy original, plus a `SequenceMatcher`
   corpus at both `autojunk` settings with `len(b)` straddling 200.
