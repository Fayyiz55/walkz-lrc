# lindera + UniDic vs fugashi + unidic-lite

Research for porting `src/stt2lrc/romaji.py` (301 lines) from `fugashi` +
`unidic-lite` to Rust. The consumed surface is exactly `word.surface`,
`feature.pos1`, `feature.pos2`, `feature.kana`, and token order.

Method: `lindera` 6.2.0 + `embed-unidic` was built and run on the 128 lines of
`samples/m2-ja/*.lrc` (64 Japanese), with its tokens replayed through the
unmodified `romaji.py`, against the repo's own `fugashi` 1.5.2 +
`unidic_lite` 1.0.8 baseline. Verdict: **`feature.kana` has no equivalent in
lindera's UniDic schema**, so a straight port is not possible (§3).

## 1. Crate identity and version

Stable is **6.2.0** (2026-09-26) per
`https://crates.io/api/v1/crates/lindera/versions`. **No 7.0.0 exists**:
`main`'s `Cargo.toml` says `version = "7.0.0"` but `git tag v7.0.0` does not
resolve (`cargo`: `failed to find tag 'v7.0.0'`) and docs.rs serves only 6.2.0,
so the v7 facade split (`lindera-segmenter` + `lindera-analysis`, dictionary
format v3) is **unreleased**. Everything below is v6.2.0 unless marked v7.

In 6.2.0 `lindera` is one crate; `lindera-analysis` (the filter chain) is
separate and must be added explicitly — docs.rs's 6.2.0 module list is exactly
`dictionary, error, mode, segmenter, space_penalty, token, worker`
(`https://docs.rs/lindera/6.2.0/lindera/`; `lindera/src/lib.rs:1-7`).
`embed-unidic` is `["lindera-unidic/embed-unidic"]` in `lindera/Cargo.toml`,
forwarding to **`lindera-unidic` 6.2.0** (plus `build-dependencies` on
`lindera-dictionary` with `features = ["build_rs"]`). There is no
`kind = "unidic"` config; a dictionary is `embedded://unidic` or a directory
path (`https://lindera.github.io/lindera/print.html`). Verified:

```toml
[dependencies]
lindera = { version = "6.2.0", features = ["embed-unidic"] }
# lindera-analysis = "6.2.0"   # only for filters; romaji.py needs none
```

```rust
use lindera::dictionary::load_dictionary;
use lindera::mode::Mode;
use lindera::segmenter::Segmenter;
use std::borrow::Cow;

let dictionary = load_dictionary("embedded://unidic")?;
let segmenter  = Segmenter::new(Mode::Normal, dictionary, None);
for token in segmenter.segment(Cow::Borrowed(line))? {
    // token.surface, token.byte_start, token.byte_end, token.details()
}
```

## 2. Token API

`lindera/src/token.rs`, tag `v6.2.0`:

| Member | Signature | Line |
| --- | --- | ---: |
| `surface` | `pub surface: Cow<'a, str>` | 12 |
| `byte_start` | `pub byte_start: usize` | 16 |
| `byte_end` | `pub byte_end: usize` | 20 |
| `details` | `pub details: Option<Vec<Cow<'a, str>>>` | 54 |
| `details()` | `pub fn details(&mut self) -> Vec<&str>` | 126 |
| `details_iter()` | `pub fn details_iter(&mut self) -> impl Iterator<Item = &str>` | 149 |
| `get_detail()` | `pub fn get_detail(&mut self, i: usize) -> Option<&str>` | 225 |
| `get()` | `pub fn get(&mut self, name: &str) -> Option<&str>` | 273 |
| `as_value()` | `pub fn as_value(&mut self) -> Value` | 311 |

- **No `text()` method** in 6.2.0 (`grep 'fn text' token.rs` → nothing);
  `surface` is a public *field*, the only surface accessor.
- **No typed `pos()` accessor.** `get("part_of_speech")` resolves a field name
  through the schema (`token.rs:273-295`), returning `None` for
  `left_context_id`/`right_context_id`/`cost`.
- `details()` takes `&mut self` and its `Vec<&str>` borrows the token, so you
  cannot touch `byte_start` while holding it (E0502). Order is `segment()`'s
  `Vec` order, i.e. text order.

## 3. Feature column indices for UniDic

This is where the port breaks — three verified facts.

### 3a. UniDic ships two feature widths; lindera uses the narrow one

The NINJAL **source** archive (`unidic-mecab-2.1.2_src.zip`) has **21 CSV
columns = 4 fixed + 17 features**: all 756,463 rows of its `lex.csv` have 21
fields, and its `dicrc` declares `f[0]`…`f[16]` only. The NINJAL **binary**
archive (`unidic-mecab-2.1.2_bin.zip`), which `unidic-lite` 1.0.8 ships (named
in `unidic_lite/dicdir/README.md`), has **26** — `f[0]`…`f[25]`, adding
`f[17] kana`, `f[18] kanaBase`, `f[19] form`, `f[20] formBase`, `f[21] iConType`,
`f[22] fConType`, `f[23] aType`, `f[24] aConType`, `f[25] aModType`. It ships
14 files and **no CSV** — only compiled `sys.dic`/`unk.dic`.

`lindera-unidic/build.rs` (v6.2.0) fetches the **source** archive:

```rust
file_name: "unidic-mecab-2.1.2.tar.gz",
download_urls: &["https://Lindera.dev/unidic-mecab-2.1.2.tar.gz"],
md5_hash: "f4502a563e1da44747f61dcd2b269e35",
```

Its md5 matches and its `dicrc` also stops at `f[16]`, so lindera's dictionary
**structurally lacks** the `kana` column fugashi exposes as `feature.kana`.

### 3b. Schema and what `details()[i]` yields

From `lindera-unidic/metadata.json` (v6.2.0): 21 fields, the last 17 becoming
`details()`; names match `lindera-unidic/README.md`'s column table.

| `details()[i]` | Schema field | UniDic `dicrc` |
| ---: | --- | --- |
| 0 | `part_of_speech` | f[0] pos1 |
| 1 | `part_of_speech_subcategory_1` | f[1] pos2 |
| 2 | `part_of_speech_subcategory_2` | f[2] pos3 |
| 3 | `part_of_speech_subcategory_3` | f[3] pos4 |
| 4 | `conjugation_type` | f[4] cType |
| 5 | `conjugation_form` | f[5] cForm |
| 6 | `reading` | f[6] **lForm** |
| 7 | `lexeme` | f[7] lemma |
| 8 | `orthographic_surface_form` | f[8] orth |
| 9 | `phonological_surface_form` | f[9] **pron** |
| 10 | `orthographic_base_form` | f[10] orthBase |
| 11 | `phonological_base_form` | f[11] pronBase |
| 12 | `word_type` | f[12] goshu |
| 13 | `initial_mutation_type` | f[13] iType |
| 14 | `initial_mutation_form` | f[14] iForm |
| 15 | `final_mutation_type` | f[15] fType |
| 16 | `final_mutation_form` | f[16] fForm |

**`details()` returns exactly 17 entries** for a UniDic system token — not 26,
and not a short record padded to schema. Verified: for `波`,
`dictionary.word_details(id).len() == details().len() == 17`. The `*` padding
at `token.rs:203` (`details.resize(expected_len, Cow::Borrowed("*"))`) fires
only when a record is *shorter* than the schema's custom-field count, which
never happens for system entries — so the usual "`*`-padded CSV" trap is
absent; the **width** trap is what bites.

### 3c. No column equals `feature.kana`

`fugashi`'s field 17 is `kana`, corroborated by `unidic-lite`'s `dicdir/dicrc`
(`; f[17]: kana`) and by `fugashi`'s `UnidicFeatures26` namedtuple (18th field
`kana`); every token's `feature` has **26** entries, `None` for unknowns.
Against 379 identically-segmented corpus tokens, `details()[6]` (`reading`,
lForm) equals `kana` on 296 (78.1%) and `details()[9]`
(`phonological_surface_form`, pron) on **331 (87.3%)**.

`details()[6]` is the **lemma** reading, i.e. a different word: `待っ` → `マツ`,
`笑っ` → `ワラウ`, `遠のい` → `トオノク`. `details()[9]` (`pron`) is the right
*kind* of value but diverges on vowel length and particles: `一等` → `イットー`
vs `イットウ`; `こんにちは` → `コンニチワ` vs `コンニチハ`; `は` → `ワ` vs `ハ`.
End-to-end through unmodified `romaji.py` against the LRCs' own 64 romaji
reference lines:

| tokenizer | mean similarity | exact |
| --- | ---: | ---: |
| `fugashi` + `unidic-lite` (baseline) | 0.9935 | 43/64 |
| lindera, `kana` = `details()[6]` | 0.9160 | 15/64 |
| lindera, `kana` = `details()[9]` | **0.9937** | **41/64** |

`details()[9]` matches baseline mean but loses 2 exact lines, both
vowel-lengthening (`遠のいた` → `tounoita` vs `toonoita`; `一等星` → `ichi tou
see` vs `ichi tou sei`). **No column of the 17 is a drop-in replacement.**

### 3d. Is the missing column recoverable?

- **Custom schema + `lindera build`.** `Schema::validate_fields` only requires
  `row.len() >= fields.len()` (`schema.rs:142-150`), so a wider schema is
  accepted — but the source CSV has 21 columns with no `kana`, and the binary
  archive ships no CSV, so recovering `kana` needs a MeCab-side `sys.dic` dump.
- **`lindera-unidic-cwj`/`-csj`** carry a 33-field schema including `kana`
  (`lindera-unidic-cwj/metadata.json` on `main`: fields 24-27 are `kana`,
  `kana_base`, `form`, `form_base`). **Not verified as a drop-in**: different
  lexicon (CWJ/CSJ, ~1.2 GB), and neither crate exists on crates.io.

## 4. Segmentation differences vs MeCab + unidic-lite

**62/64 Japanese corpus lines segment identically.** Both failures are one bug.

### 4a. ASCII letter runs split per character

| input | fugashi | lindera 6.2.0 `unidic` |
| --- | --- | --- |
| `空中散歩のSOS` | `空中 散歩 の SOS` | `空中 散歩 の S O S` |
| `abc` | `abc` | `a b c` |
| `supercalifragilistic` | one token | one token |

UniDic's `lex.csv` has single-letter entries (`S,5978,…,記号,文字,…`, likewise
`O`, `a`, `b`, `c`), and 6.2.0 takes them per character. `unidic-lite` returns
one `名詞,普通名詞,一般` unknown instead. This is a **dictionary** property, not
the segmenter: `embed-ipadic` returns `SOS` whole. **Not fixed by the v6
switches** — all four combinations of `unknown_word_ladder(false)` and
`max_grouping_len(Some(24))` still give `["空中","散歩","の","S","O","S"]` — and
**not fixed on `main` (v7)** either.

Consequence: `romaji.py`'s ASCII fast path
(`_ASCII_WORD = re.compile(r"^[A-Za-z0-9][A-Za-z0-9'’&+.\-]*$")`, `:84`, applied
at `:179`) never fires. Each letter has `pos1=記号`, which **is** in
`_PUNCTUATION` (`:82`), so it takes the punctuation branch and does
`out.append(surface)` rather than `emit(...)` — no space inserted, hence the
observed `kuuchuu sanpo noSOS`. **Genuine output regression.**

### 4b. Whitespace and U+3000

`fugashi` emits U+3000 as a `空白` token and U+0020 as nothing. `lindera` 6.2.0
drops U+0020 too (`segmenter.rs:234` `keep_whitespace: false, // Default: ignore
whitespace for MeCab compatibility`), but maps **U+3000 to `名詞,普通名詞`**:

```
== "そう\u{3000}です"
   "そう"      unk=false  pos1=Some("副詞")
   "\u{3000}"  unk=true   pos1=Some("名詞")     <-- fugashi: 空白
   "です"      unk=false  pos1=Some("助動詞")
```

`空白` is in `_PUNCTUATION` and that branch flushes and sets `space = True`
(`romaji.py:164-168`). As `名詞` it takes the kana path instead, where
`details()[i]` is `"*"` — truthy — so `to_hiragana("*")` emits a literal `*`.
Verified: `'　です'` → `'*desu'`. **v7 fixes this** (`pos1=Some("空白")`).

### 4c. Normalization — off by default on the `Segmenter` path

Character filters belong to `lindera-analysis`'s `Tokenizer`; the default config
is empty (`lindera-analysis/src/tokenizer.rs:72`, `"character_filters": []`;
`:83-84` re-inserts one when absent). `Segmenter::new` has no normalization
stage and `segmenter.rs` has no `normalize`/`nfkc` path. Verified: `ﾃｽﾄ` stays
`ﾃｽﾄ`, `ＡＢＣ` stays full-width — **nothing to disable** for surface fidelity.
(`ヴァイオリン` → `reading=バイオリン` is UniDic data, not a filter.)

### 4d. OOV and POS drift

`fugashi` gives ASCII runs `名詞,普通名詞,一般` from `unk.def`'s ALPHA entry;
lindera gives `記号,文字` because it hit the single-letter entries first.
Half-width `ｱｲｳ`/`XYZ` give `名詞,普通名詞` with `reading=*` in lindera,
`kana=None` in fugashi. One `pos1`/`pos2` pair differed in the 128-line replay
(`波`: `接尾辞/名詞的` vs `名詞/普通名詞`): POS is "same in the common case, not
guaranteed identical".

## 5. Dictionary build and distribution

- **Embedding builds from source at build time.** On 6.2.0,
  `build_embedded_dictionary` (`lindera-dictionary/src/assets.rs:832`) reads
  `metadata.json`, then `fetch()` downloads and *builds* the dictionary —
  confirmed by `build.rs`'s `download_urls` + `md5_hash` (md5 verified against
  the live tarball). Needs network to `lindera.dev` on first build;
  `LINDERA_BUILD_DICTIONARY_CACHE_DIR` caches it. The docs' claim that `embed-*`
  builds "download the published dictionary" is **v7**, not 6.2.0.
- **Size.** `lindera-unidic-6.2.0.zip`: **46,359,822 B compressed, 199,315,072 B
  unpacked**, 11 files (`matrix.mtx` 71.5 MB, `dict.words` 106.3 MB).
- **Without embedding:** `lindera download unidic`, or the release asset
  `lindera-unidic-6.2.0.zip` under
  `https://github.com/lindera/lindera/releases/download/v6.2.0/` (verified 200).
  The crates.io package ships no dictionary — only `build.rs`, `metadata.json`,
  and a `dummy_input` fallback.
- **From source:** `lindera build --src <unidic-mecab-2.1.2_src> --dest <dir>
  --metadata <metadata.json> --context-id-freq <context_id_freq.txt>`; source zip
  at `https://clrd.ninjal.ac.jp/unidic_archive/cwj/2.1.2/unidic-mecab-2.1.2_src.zip`.
- **Licence.** `unidic-mecab` is triple-licensed GPL / LGPL / **BSD** by the
  UniDic Consortium (`unidic-mecab-2.1.2/COPYING`, reproduced in
  `unidic_lite/dicdir/COPYING`). The release asset ships `NOTICE.txt` with the
  BSD 3-clause text ("Copyright (c) 2011-2017, The UniDic Consortium"), which
  binary redistribution **must reproduce**. lindera's own code is MIT.

## 6. Determinism, cost, threading

- **Deterministic.** 200 repeated `segment()` calls over
  `"待って わかってよ 空中散歩のSOS"` produced identical tokens — a Viterbi best
  path over a fixed cost matrix.
- **Cost.** Release-mode **4.3 µs/line** for a 20-char line (2000 lines, 22,000
  tokens, 8.7 ms). `romaji.py` already calls the tagger once per line (`:159`).
- **Construct once.** `Segmenter::new` loads and validates the dictionary; build
  it once, mirroring `@lru_cache(maxsize=1)` (`romaji.py:87`).
- **`Send + Sync`.** Verified by compiling
  `fn assert_send_sync<T: Send + Sync>() {}; assert_send_sync::<Segmenter>();`.
  `segment(&self, …)` takes `&self`, so one shared segmenter works across
  threads; workers are per-thread.

## 7. Semantic traps and port consequences

1. **`feature.kana` does not exist in lindera's UniDic.** The 17 custom fields
   are UniDic `f[0]`..`f[16]`; `kana` is `f[17]`, present only in the *binary*
   dictionary lindera does not use. No port-exact substitute; best is
   `details()[9]` at 87.3%, wrong on vowel length and particles.
2. **`details()[6]` is a trap with an inviting name.** It is `reading`, but it is
   語彙素読み/lForm — the lemma reading. Used as `kana` it yields
   `matsu te wakaru te yo` and drops the corpus match from 0.9937 to 0.9160.
3. **`"*"` is not empty.** `romaji.py:184` does `feature.kana or surface`, which
   works because fugashi yields `""`/`None`. Lindera's metadata
   `default_field_value` is `"*"` (`unidic_metadata.json:7`), which is truthy, so
   the fallback never fires. Map `"*"` → `""`. Verified: `'　です'` → `'*desu'`.
4. **`_merges()` also reads `kana`.** `romaji.py:205`
   (`feature.kana in ("テ", "デ")`) decides whether a 接続助詞 joins the previous
   verb. `details()[9]` gives `テ`/`デ`, matching fugashi; `details()[6]` gives
   `ダ` for で and breaks it. This second consumption drives a word boundary.
5. **ASCII runs split per character.** `SOS` → `S,O,S`; not fixed by
   `unknown_word_ladder(false)`, `max_grouping_len`, or v7 `main`. Affects 2/64
   corpus lines, producing `noSOS`.
6. **U+3000 is `名詞` in 6.2.0, `空白` in fugashi and in v7.** Emits a literal
   `*` via trap 3. `keep_whitespace(true)` does not help — it emits U+0020 as
   `" "` with `unk=true`, still not `空白`, and changes the lattice.
7. **Width differs from the classic MeCab story.** IPADIC `details()` is 9;
   UniDic's here is **17**, not 26 — indices copied from a unidic-lite tutorial
   (where `kana` is 17) are both off-by-one and out of range.
8. **`details()` takes `&mut self`** (§2): cannot read `byte_start`/`surface`
   while holding it; clone scalars first.
9. **`pos1`/`pos2` are not perfectly stable.** `波` drifted between engines; both
   feed `_merges()` (`romaji.py:196-208`, keying on `助動詞`, `動詞`+`非自立`,
   `助詞`+`副助詞`, `助詞`+`接続助詞`), so merge decisions can flip.
10. **v7 is not installable** (§1): pin 6.2.0 and patch traps 5-6, or vendor
    `main` by git ref (unstable).

**Explicitly unverified** (not tested, do not treat as solutions):

- Whether `lindera-unidic-cwj`/`-csj` reproduce `unidic-mecab-2.1.2` readings.
  They carry `kana`, but are a different lexicon and are not on crates.io.
- Whether a later v7 commit fixes the ASCII-run split. Tested only against
  `branch = "main"`, where it does not.
- Whether a MeCab dump of `sys.dic` can supply `f[17]` as a custom lexicon
  column for `lindera build`. Plausible (`schema.rs:142`), untested.

## Recommendation

**lindera 6.2.0 cannot reproduce `romaji.py`'s analyser consumption as-is.**
Segmentation is 97% aligned; cost, determinism, threading and vendoring are all
fine — but `feature.kana` has no equivalent, and the best substitute silently
changes vowel length and some particle readings. It is read twice: for display
(`romaji.py:184`) and for merge decisions (`romaji.py:205`).

1. **Decide `kana` first — it is the gate.** Two honest options:
   - **Accept `pron` (`details()[9]`) and re-baseline.** Mean similarity is
     statistically identical (0.9937 vs 0.9935) but exact matches drop 43→41.
     This is a *behaviour change*, not a port: `遠のいた` → `tounoita`,
     `一等星` → `ichi tou see`. Record it as an accepted deviation.
   - **Keep the Python sidecar for `to_romaji`.** The only route that preserves
     `feature.kana` today.
2. **Config.** `lindera = { version = "6.2.0", features = ["embed-unidic"] }`;
   load once with `load_dictionary("embedded://unidic")`, build one
   `Segmenter::new(Mode::Normal, dict, None)`, reuse it. Use `Segmenter`, not
   `Tokenizer` — normalization is already off on that path.
3. **Column contract.** `surface` → `token.surface`; `pos1` → `details()[0]`;
   `pos2` → `details()[1]`; `kana` → `details()[9]` with `"*"` → `""`.
   Never `details()[6]`.
4. **Patch trap 5 (ASCII).** Pre-split on `_ASCII_WORD`-shaped runs and send
   only Japanese spans to lindera — closest to `romaji.py:179`.
5. **Patch trap 6 (U+3000).** Treat a surface of only U+3000 as `空白`, or move
   to v7 when released (it fixes this at source).
6. **Gate on recorded cases.** `tests/test_romaji.py` pins `「なんて」`,
   `待って わかってよ`, `空中散歩のSOS`, `僕は僕は僕は`, `歌を歌う`,
   `フィールドの向こう`. `空中散歩のSOS` fails on 6.2.0 without patch 4 — the
   cheapest proof the port is correct.

With patches 4-5 plus the `pron` re-baseline, lindera replaces fugashi with no C
dependency and a 199 MB embedded dictionary. If `kana` must be bit-identical,
the Python sidecar stays.
