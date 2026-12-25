"""Unit tests for the four preprocessing regimes.

Run from the repository root:  python -m pytest tests -v
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import (  # noqa: E402
    EMOJI_AFFECT_MAP,
    NEGATION_WORDS,
    PROTECTED_DOUBLE_WORDS,
    SLANG_DICT_P1PLUS,
    SLANG_DICT_V1,
    preprocess_p0,
    preprocess_p1,
    preprocess_p1plus,
    preprocess_p2,
)


# ---------- P0 ----------
def test_p0_keeps_emoji_punctuation_slang_and_negation():
    assert preprocess_p0("GAK Setuju!!! 😡") == "gak setuju!!! 😡"


def test_p0_removes_url_and_unescapes_html():
    assert preprocess_p0("Cek https://contoh.id/a?b=1 A &amp; B") == "cek a & b"


def test_p0_applies_nfkc_and_collapses_whitespace():
    assert preprocess_p0("ＰＰ\n  Tunas\t") == "pp tunas"


# ---------- P1 ----------
@pytest.mark.parametrize("word", ["maaf", "saat", "tunggu", "manfaat"])
def test_p1_preserves_standard_double_letters(word):
    assert preprocess_p1(word) == word


def test_p1_shortens_elongation_to_protected_form():
    assert preprocess_p1("maaaaf tungguuu") == "maaf tunggu"


@pytest.mark.parametrize("slang", ["gak", "gk", "nggak", "ga", "tdk"])
def test_p1_maps_negation_slang_to_tidak(slang):
    assert preprocess_p1(slang) == "tidak"


@pytest.mark.parametrize("negation", ["tidak", "bukan", "jangan", "belum"])
def test_p1_and_p1plus_keep_negation(negation):
    text = f"{negation} setuju"
    assert negation in preprocess_p1(text).split()
    assert negation in preprocess_p1plus(text).split()


def test_p1_expands_numeral_reduplication():
    assert preprocess_p1("anak2") == "anak anak"


def test_p1_expands_policy_terms():
    assert preprocess_p1("judol sosmed") == "judi online media sosial"


def test_p1_drops_mentions_emoji_and_punctuation():
    assert preprocess_p1("@budi_01 setuju!! 😡") == "setuju"


# ---------- P1+ ----------
@pytest.mark.parametrize(
    "emoji, word",
    [("😡", "marah"), ("😭", "sedih"), ("👎", "tidak setuju"), ("👍", "setuju"), ("🗿", "datar")],
)
def test_p1plus_verbalizes_emoji(emoji, word):
    assert preprocess_p1plus(f"aturan {emoji}") == f"aturan {word}"


def test_p1plus_deduplicates_consecutive_emoji():
    assert preprocess_p1plus("aturan 😭😭😭 😭") == "aturan sedih"


def test_p1plus_keeps_question_and_exclamation_as_single_tokens():
    assert preprocess_p1plus("Kenapa??? Hapus!!!") == "kenapa ? hapus !"


def test_p1plus_does_not_map_sarcasm_to_positive_words():
    assert preprocess_p1("kocak") == "lucu"
    assert preprocess_p1plus("kocak") == "kocak"
    assert preprocess_p1plus("wkwkwkwk") == "haha"


# ---------- P2 ----------
def test_p2_removes_every_negation_word():
    out = preprocess_p2("tidak bukan jangan belum tanpa kurang melarang")
    assert not set(out.split()) & NEGATION_WORDS
    assert out == "larang"


def test_p2_loses_the_marker_of_rejection_in_a_constructed_example():
    assert preprocess_p2("Jangan urus sosmed dulu, tertibkan judol!") == "urus media sosial tertib judi online"


def test_p2_removes_digits_and_stems():
    assert preprocess_p2("Pemerintah melarang 16 permainan") == "perintah larang main"


# ---------- shared behavior and resources ----------
@pytest.mark.parametrize("func", [preprocess_p0, preprocess_p1, preprocess_p1plus, preprocess_p2])
def test_empty_input_returns_empty_string(func):
    assert func("") == ""
    assert func("   ") == ""


def test_p1plus_lexicon_is_v1_minus_ten_unsafe_entries():
    removed = set(SLANG_DICT_V1) - set(SLANG_DICT_P1PLUS)
    assert removed == {"kocak", "ngakak", "wkwk", "wkwkwk", "kwkwk", "haha", "hahaha", "cuy", "guys", "bro"}
    assert all(SLANG_DICT_V1[k] == v for k, v in SLANG_DICT_P1PLUS.items())


def test_resource_sizes():
    assert len(SLANG_DICT_V1) == 387
    assert len(SLANG_DICT_P1PLUS) == 377
    assert len(PROTECTED_DOUBLE_WORDS) == 136
    assert len(EMOJI_AFFECT_MAP) == 38


def test_resources_match_the_notebook():
    """The JSON files must equal the dictionaries defined in the V2 notebook."""
    notebook = json.loads(
        (ROOT / "notebooks" / "PP_Tunas_Domain_Shift_Sentiment_Pipeline.ipynb").read_text(encoding="utf-8")
    )
    cell = next(
        "".join(c["source"])
        for c in notebook["cells"]
        if c["cell_type"] == "code" and "PROTECTED_DOUBLE_WORDS = {" in "".join(c["source"])
    )
    block = cell[cell.index("PROTECTED_DOUBLE_WORDS = {") : cell.index("with (OUT_TABLES_DIR")]
    scope: dict = {}
    exec(block, scope)
    assert scope["SLANG_DICT_V1"] == SLANG_DICT_V1
    assert scope["SLANG_DICT_P1PLUS"] == SLANG_DICT_P1PLUS
    assert scope["PROTECTED_DOUBLE_WORDS"] == PROTECTED_DOUBLE_WORDS
    assert scope["EMOJI_AFFECT_MAP"] == EMOJI_AFFECT_MAP
