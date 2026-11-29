"""Hepburn conformance, from chinazane/japanese-vocab-formatter's ROMAJI_RULES.

That document is a pronunciation spec: し→shi (not si), つ→tsu (not tu), ふ→fu (not
hu), を→o, particle は→wa, particle へ→e, small っ doubles the next consonant,
ー extends the previous vowel, katakana follows hiragana exactly.

Where the two sources disagree the *library* wins, and the disagreements are
pinned explicitly below so they cannot drift back:

* the spec teaches with dot separators (`ga·kkou`); library lines use spaces
* katakana long ー after お: spec `koo·to`, library `moudo` (`ou`)
* the spec is per-word vocabulary, so nothing there covers particles *inside* a
  phrase or the library's phrase grouping
"""

from __future__ import annotations

import pytest

from stt2lrc.romaji import romanize_kana

# Straight from the spec's tables and examples.
TABLE = [
    ("あ", "a"), ("い", "i"), ("う", "u"), ("え", "e"), ("お", "o"),
    ("か", "ka"), ("き", "ki"), ("く", "ku"), ("け", "ke"), ("こ", "ko"),
    ("さ", "sa"), ("し", "shi"), ("す", "su"), ("せ", "se"), ("そ", "so"),
    ("た", "ta"), ("ち", "chi"), ("つ", "tsu"), ("て", "te"), ("と", "to"),
    ("な", "na"), ("に", "ni"), ("ぬ", "nu"), ("ね", "ne"), ("の", "no"),
    ("は", "ha"), ("ひ", "hi"), ("ふ", "fu"), ("へ", "he"), ("ほ", "ho"),
    ("ま", "ma"), ("み", "mi"), ("む", "mu"), ("め", "me"), ("も", "mo"),
    ("や", "ya"), ("ゆ", "yu"), ("よ", "yo"),
    ("ら", "ra"), ("り", "ri"), ("る", "ru"), ("れ", "re"), ("ろ", "ro"),
    ("わ", "wa"), ("を", "o"), ("ん", "n"),
]

DOUBLED = [
    ("がっこう", "gakkou"),
    ("きって", "kitte"),
    ("ざっし", "zasshi"),
    ("まっちゃ", "matcha"),
]

LONG_VOWELS = [
    ("きょうしつ", "kyoushitsu"),
    ("せんせい", "sensei"),
    ("でんしゃ", "densha"),
    ("じどうしゃ", "jidousha"),
    ("ぎんこう", "ginkou"),
    ("えんぴつ", "enpitsu"),
]


@pytest.mark.parametrize(("kana", "expected"), TABLE)
def test_every_mora_in_the_spec(kana: str, expected: str) -> None:
    assert romanize_kana(kana) == expected


@pytest.mark.parametrize(("kana", "expected"), DOUBLED)
def test_double_consonants(kana: str, expected: str) -> None:
    assert romanize_kana(kana) == expected


@pytest.mark.parametrize(("kana", "expected"), LONG_VOWELS)
def test_long_vowels_double(kana: str, expected: str) -> None:
    assert romanize_kana(kana) == expected


def test_katakana_follows_hiragana() -> None:
    assert romanize_kana("コンビニ") == "konbini"
    assert romanize_kana("ビール") == "biiru"
    assert romanize_kana("デパート") == "depaato"


@pytest.mark.parametrize(
    ("katakana", "spec", "library"),
    [
        ("コート", "kooto", "kouto"),
        ("ノート", "nooto", "nouto"),
    ],
)
def test_library_long_o_after_katakana(katakana: str, spec: str, library: str) -> None:
    """Spec says `koo·to`: the library writes `ou`. Library wins, documented here."""
    assert romanize_kana(katakana) == library
    assert romanize_kana(katakana) != spec


def test_spec_has_no_gaps_in_its_own_tables() -> None:
    """Every mora the spec documents is one we can romanise."""
    missing = [kana for kana, _ in TABLE + DOUBLED + LONG_VOWELS if romanize_kana(kana) == kana]
    assert missing == []


def test_katakana_word_miscategorised_as_symbol_is_not_raw() -> None:
    """unidic tags ぎ in さえぎ as 記号; it must still romanise, not print raw."""
    from stt2lrc.romaji import to_romaji

    assert to_romaji("さえぎった") == "saegitta"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("待って、わかってよ。", "matte、wakatte yo。"),
        ("愛を…そして", "ai o…soshite"),
        ("Hello, world", "Hello, world"),
        ("「なんて」もっと", "「nante」motto"),
    ],
)
def test_punctuation_spacing_follows_the_library(text: str, expected: str) -> None:
    """Japanese marks bind (`matte、wakatte`); Latin ones keep their space."""
    from stt2lrc.romaji import to_romaji

    assert to_romaji(text) == expected
