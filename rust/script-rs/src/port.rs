//! The Rust port of `src/stt2lrc/script.py`.
//!
//! One normalisation has to be identical on both sides of an alignment or the match silently
//! degrades: NFKC (so half-width katakana and full-width Latin collapse), katakana folded to
//! hiragana, lowercased, and stripped to letters and digits. Japanese punctuation never survives
//! folding, which is what makes `「nante」` and `nante` comparable.
//!
//! The character predicates are Python's, not Rust's. `str.isalpha` is general category `L*`
//! and `str.isalnum` is `L* + N*`; Rust's `char::is_alphabetic` is the *Alphabetic* derived
//! property, which also counts combining marks such as the Devanagari vowel sign `ि` (Mc).
//! Recorded case `fold("कि ٣٤")` expects `"क٣٤"` and a `is_alphabetic` port returns `"कि٣٤"`.

#![forbid(unsafe_code)]

use unicode_general_category::{GeneralCategory, get_general_category};

/// Kana: hiragana, katakana and the half-width block.
const KANA: &[(u32, u32)] = &[(0x3041, 0x309F), (0x30A1, 0x30FF), (0xFF66, 0xFF9F)];

/// Kanji, including compatibility ideographs.
const KANJI: &[(u32, u32)] = &[(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF)];

/// Katakana that folds to hiragana: U+30A1..U+30F6.
const KATAKANA: (u32, u32) = (0x30A1, 0x30F7);

/// The distance from katakana to its hiragana twin: ア (0x30A1) - あ (0x3041).
const KATAKANA_TO_HIRAGANA: u32 = 0x30A1 - 0x3041;

/// Iteration marks and the small ke: `々〆ヶ` count as kanji in `has_kanji`.
const KANJI_MARKS: [char; 3] = ['\u{3005}', '\u{3006}', '\u{30F6}'];

fn in_ranges(code: u32, ranges: &[(u32, u32)]) -> bool {
    ranges
        .iter()
        .any(|&(low, high)| low <= code && code <= high)
}

/// Python's `str.isalpha`: general category `Lu`, `Ll`, `Lt`, `Lm` or `Lo`.
fn py_isalpha(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
    )
}

/// Python's `str.isalnum`: `L*` or `N*` — which admits `²`, `Ⅻ` and `٣`.
fn py_isalnum(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

/// Port of `has_kana` (`src/stt2lrc/script.py:27`).
pub fn has_kana(text: String) -> Result<bool, String> {
    Ok(text.chars().any(|ch| in_ranges(ch as u32, KANA)))
}

/// Port of `has_kanji` (`src/stt2lrc/script.py:32`).
pub fn has_kanji(text: String) -> Result<bool, String> {
    Ok(text
        .chars()
        .any(|ch| in_ranges(ch as u32, KANJI) || KANJI_MARKS.contains(&ch)))
}

/// Port of `has_japanese` (`src/stt2lrc/script.py:37`).
pub fn has_japanese(text: String) -> Result<bool, String> {
    Ok(has_kana(text.clone())? || has_kanji(text)?)
}

/// Port of `is_latin_only` (`src/stt2lrc/script.py:42`).
pub fn is_latin_only(text: String) -> Result<bool, String> {
    if has_japanese(text.clone())? {
        return Ok(false);
    }
    Ok(text.chars().any(py_isalpha))
}

/// Port of `to_hiragana` (`src/stt2lrc/script.py:47`).
pub fn to_hiragana(text: String) -> Result<String, String> {
    Ok(text
        .chars()
        .map(|ch| {
            let code = ch as u32;
            if (KATAKANA.0..KATAKANA.1).contains(&code) {
                char::from_u32(code - KATAKANA_TO_HIRAGANA).unwrap_or(ch)
            } else {
                ch
            }
        })
        .collect())
}

/// Port of `fold` (`src/stt2lrc/script.py:53`).
///
/// `unicodedata.normalize("NFKC", _)`, then `str.lower()`, then `str.isalnum`.
pub fn fold(text: String) -> Result<String, String> {
    let normalised = to_hiragana(nfkc(&text))?;
    let lowered: String = normalised.to_lowercase();
    Ok(lowered.chars().filter(|&ch| py_isalnum(ch)).collect())
}

/// NFKC, with the same decomposition Python's `unicodedata` uses.
fn nfkc(text: &str) -> String {
    unicode_normalization::UnicodeNormalization::nfkc(text).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fold_of(text: &str) -> String {
        fold(text.to_string()).expect("fold never raises")
    }

    #[test]
    fn katakana_folds_to_hiragana() {
        assert_eq!(to_hiragana("カタカナ".into()).unwrap(), "かたかな");
        // The long-vowel mark is outside the fold range and stays.
        assert_eq!(to_hiragana("ソーラ".into()).unwrap(), "そーら");
    }

    #[test]
    fn fold_drops_punctuation_and_case() {
        assert_eq!(fold_of("「nante」"), "nante");
        assert_eq!(fold_of("ＮＡＮＴＥ"), "nante");
    }

    #[test]
    fn fold_collapses_half_width_katakana_through_nfkc() {
        // Half-width ｶﾀｶﾅ is NFKC-composed to カタカナ, then folded.
        assert_eq!(fold_of("ｶﾀｶﾅ"), "かたかな");
    }

    #[test]
    fn fold_keeps_digits_and_rejects_symbols() {
        assert_eq!(fold_of("a 1 - 2!"), "a12");
        // NFKC decomposes the compatibility forms first: `²` becomes `2` and `Ⅻ`
        // becomes `xii`, so the alphanumeric filter never sees them as exotic.
        assert_eq!(fold_of("x²+1"), "x21");
        assert_eq!(fold_of("Ⅻ+1"), "xii1");
    }

    #[test]
    fn fold_rejects_combining_marks_where_rust_would_keep_them() {
        // The recorded divergence: `ि` (Mc) is Alphabetic in Rust's derived
        // property but not `isalpha`/`isalnum` in Python.
        assert_eq!(fold_of("कि ٣٤"), "क٣٤");
    }

    #[test]
    fn kanji_includes_the_iteration_marks() {
        assert!(has_kanji("時々".into()).unwrap());
        assert!(has_kanji("〆".into()).unwrap());
        assert!(!has_kanji("かたかな".into()).unwrap());
    }

    #[test]
    fn latin_only_ignores_punctuation_only_lines() {
        assert!(is_latin_only("hello".into()).unwrap());
        assert!(!is_latin_only("123".into()).unwrap());
        assert!(!is_latin_only("hello 日".into()).unwrap());
    }
}
