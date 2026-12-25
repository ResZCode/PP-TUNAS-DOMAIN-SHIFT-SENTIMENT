"""Preprocessing regimes P0, P1, P1+ and P2 for Indonesian sentiment text.

This module is a standalone port of cell 6 of
``notebooks/PP_Tunas_Domain_Shift_Sentiment_Pipeline.ipynb``. The rules are unchanged;
the lexicons are read from ``resources/`` instead of being defined inline.

    P0   minimal: NFKC, HTML unescape, URL removal, lowercasing, whitespace
    P1   P0 + mention/symbol removal, elongation handling, full slang lexicon
    P1+  P1 variant that verbalizes emoji, keeps "!" and "?", and skips slang
         entries that distort sarcasm
    P2   P1 + digit removal, stopword removal (negation included), stemming

P2 needs PySastrawi. P0, P1 and P1+ use only the standard library.
"""

from __future__ import annotations

import html
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

RESOURCE_DIR = Path(__file__).resolve().parent.parent / "resources"


def _load_json(name: str):
    with (RESOURCE_DIR / name).open(encoding="utf-8") as handle:
        return json.load(handle)


SLANG_DICT_V1: dict[str, str] = _load_json("slang_dict_v1.json")
SLANG_DICT_P1PLUS: dict[str, str] = _load_json("slang_dict_p1plus.json")
PROTECTED_DOUBLE_WORDS: frozenset[str] = frozenset(_load_json("protected_double_words.json"))
EMOJI_AFFECT_MAP: dict[str, str] = _load_json("emoji_affect_map_p1plus.json")

# Words added in the notebook to the default Sastrawi stopword list for P2.
EXTRA_STOPWORDS: frozenset[str] = frozenset(
    """
    tidak bukan jangan belum tanpa kurang sangat banget tapi tetapi namun
    padahal karena kalau jika agar supaya yang dan atau di ke dari pada untuk
    dengan ini itu saya aku kamu kita kami mereka dia nya ya yah sih kok lah
    dong kan deh mah saja cuma hanya juga sudah masih lagi akan bisa harus
    memang ada jadi begitu begini
    """.split()
)
NEGATION_WORDS: frozenset[str] = frozenset({"tidak", "bukan", "jangan", "belum", "tanpa", "kurang"})

URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_\.]+")
REDUPLICATION_RE = re.compile(r"([a-z]+)[²2]\b")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
NON_ALNUM_KEEP_PUNCT_RE = re.compile(r"[^a-z0-9\s!?]+")
DIGITS_RE = re.compile(r"\d+")
MULTI_SPACE_RE = re.compile(r"\s+")
ELONG_3PLUS_RE = re.compile(r"(.)\1{2,}")
ELONG_2PLUS_RE = re.compile(r"(.)\1+")
LAUGH_RE = re.compile(r"^(?:wk|kw|ha|he|hi|hu){2,}[a-z]*$")


def _squeeze(text: str) -> str:
    return MULTI_SPACE_RE.sub(" ", text).strip()


@lru_cache(maxsize=1)
def _sastrawi():
    """Return (stemmer, stopword set). Imported lazily: only P2 needs it."""
    try:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    except ImportError as exc:
        raise ImportError("preprocess_p2 requires PySastrawi: pip install PySastrawi") from exc
    stopwords = frozenset(StopWordRemoverFactory().get_stop_words()) | EXTRA_STOPWORDS
    return StemmerFactory().create_stemmer(), stopwords


@lru_cache(maxsize=None)
def _stem(token: str) -> str:
    return _sastrawi()[0].stem(token)


def normalize_elongation_token(token: str, slang_dict: dict[str, str], map_laugh_to_tertawa: bool = True) -> str:
    """Shorten elongated letters while protecting standard double letters."""
    if LAUGH_RE.match(token):
        return "tertawa" if map_laugh_to_tertawa else "haha"
    if ELONG_3PLUS_RE.search(token):
        double = ELONG_3PLUS_RE.sub(r"\1\1", token)
        if double in PROTECTED_DOUBLE_WORDS or double in slang_dict:
            return double
        single = ELONG_3PLUS_RE.sub(r"\1", token)
        if single in PROTECTED_DOUBLE_WORDS or single in slang_dict:
            return single
        flat = ELONG_2PLUS_RE.sub(r"\1", single)
        if flat in slang_dict:
            return flat
        return single
    return token


def verbalize_emojis(text: str) -> str:
    """Replace mapped emoji with an affect word; collapse consecutive repeats."""
    out: list[str] = []
    last_affect = None
    for char in text:
        if char in EMOJI_AFFECT_MAP:
            affect = EMOJI_AFFECT_MAP[char]
            if affect != last_affect:
                out.append(affect)
                last_affect = affect
        else:
            out.append(char)
            if not char.isspace():
                last_affect = None
    return "".join(out)


def preprocess_p0(text: str) -> str:
    """Minimal normalization. Emoji, punctuation, slang and negation are kept."""
    out = unicodedata.normalize("NFKC", html.unescape(str(text)))
    out = URL_RE.sub(" ", out)
    return _squeeze(out.lower())


def preprocess_p1(text: str) -> str:
    """Conservative slang normalization. Negation is kept."""
    out = MENTION_RE.sub(" ", preprocess_p0(text))
    out = REDUPLICATION_RE.sub(r"\1 \1", out)
    out = NON_ALNUM_RE.sub(" ", out)
    tokens: list[str] = []
    for token in out.split():
        token = normalize_elongation_token(token, SLANG_DICT_V1, map_laugh_to_tertawa=True)
        tokens.extend(SLANG_DICT_V1.get(token, token).split())
    return _squeeze(" ".join(tokens))


def preprocess_p1plus(text: str) -> str:
    """Pragmatic, emoji-aware variant of P1. Negation, "!" and "?" are kept."""
    out = MENTION_RE.sub(" ", preprocess_p0(text))
    out = verbalize_emojis(out)
    out = REDUPLICATION_RE.sub(r"\1 \1", out)
    out = re.sub(r"!+", " ! ", out)
    out = re.sub(r"\?+", " ? ", out)
    out = NON_ALNUM_KEEP_PUNCT_RE.sub(" ", out)
    tokens: list[str] = []
    for token in out.split():
        if token in {"!", "?"}:
            tokens.append(token)
            continue
        token = normalize_elongation_token(token, SLANG_DICT_P1PLUS, map_laugh_to_tertawa=False)
        tokens.extend(SLANG_DICT_P1PLUS.get(token, token).split())
    return _squeeze(" ".join(tokens))


def preprocess_p2(text: str) -> str:
    """Aggressive regime: P1, then digits, stopwords (with negation) and affixes go."""
    _, stopwords = _sastrawi()
    out = DIGITS_RE.sub(" ", preprocess_p1(text))
    tokens = [t for t in out.split() if len(t) > 1 and t not in stopwords]
    stems = [_stem(t) for t in tokens]
    return " ".join(t for t in stems if t and t not in stopwords).strip()


PREPROCESSORS = {
    "P0": preprocess_p0,
    "P1": preprocess_p1,
    "P1+": preprocess_p1plus,
    "P2": preprocess_p2,
}
