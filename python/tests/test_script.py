"""Script folding: one normalisation for both sides of a match."""

from stt2lrc import script


def test_fold_unifies_scripts_and_drops_punctuation() -> None:
    assert script.fold("「なんて」") == "なんて"
    assert script.fold("ボクは") == "ぼくは"
    assert script.fold("ｶﾀｶﾅ") == "かたかな"
    assert script.fold("ＢＯＫＵ　は") == "bokuは"
    # Kanji are left alone: fold unifies kana width and case, it does not read.
    assert script.fold("待って わかってよ") == "待ってわかってよ"
    assert script.fold("SOS です") == "sosです"
    assert script.fold("、。！？…") == ""


def test_fold_makes_the_two_sides_comparable() -> None:
    # The romaji twin of a Japanese line folds to something else entirely, which
    # is why alignment compares Japanese to Japanese, never to romaji.
    assert script.fold("待って") != script.fold("matte")


def test_script_classification() -> None:
    assert script.has_japanese("待って")
    assert script.has_japanese("漢字")
    assert script.has_japanese("ｶﾀｶﾅ")
    assert not script.has_japanese("matte wakatte yo")
    assert script.is_latin_only("Don't Stop!")
    assert not script.is_latin_only("Don't Stop！ サブカル")
    assert not script.is_latin_only("「なんて」")
    assert script.is_latin_only("「nante」")  # brackets only around Latin


def test_to_hiragana_folds_katakana_only() -> None:
    assert script.to_hiragana("ボクは漢字") == "ぼくは漢字"
