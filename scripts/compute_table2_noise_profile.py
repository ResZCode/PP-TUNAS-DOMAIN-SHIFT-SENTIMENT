#!/usr/bin/env python3
"""Recompute the class composition and noise profile in Table 2 of the paper.

Definitions, all measured per text and reported as a percentage of texts:

    Words      median number of whitespace-separated tokens in the P0 text
    Emoji      at least one emoji in the raw text
    Elong.     a letter a-z repeated three or more times in the P0 text,
               regex ([a-z])\\1{2,}
    Slang      at least one P0 token ([a-z0-9]+) that is a key of
               resources/slang_dict_v1.json and maps to a different form.
               The lexicon has 387 entries; 365 are non-identity mappings.
               Identity entries (such as "mbg" to "mbg") are not counted.
    Negation   at least one of six markers (tidak, bukan, jangan, belum, tanpa,
               kurang) in the text after P1 and after P2

Only aggregate numbers are printed or written. Comment text is never shown.

Usage, from the repository root:
    python scripts/compute_table2_noise_profile.py --smsa-dir path/to/smsa \\
        --target-csv path/to/youtube_ood_gold_700.csv

--smsa-dir    folder with the three IndoNLU SmSA files (tab-separated, text and
              label, no header): train_preprocess.tsv, valid_preprocess.tsv, and
              test_preprocess.tsv, or train.tsv, valid.tsv, and test.tsv. Source:
              https://github.com/IndoNLP/indonlu (dataset/smsa_doc-sentiment-prosa)
--target-csv  private corpus file with the columns comment and label. It holds
              comment text and is not public. Without it, only the SmSA rows are
              computed.
--output      optional CSV path for the table
--skip-p2     skip the P2 column, which needs PySastrawi and stems every token

Requires pandas, and PySastrawi unless --skip-p2 is given.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import (  # noqa: E402
    NEGATION_WORDS,
    SLANG_DICT_V1,
    preprocess_p0,
    preprocess_p1,
    preprocess_p2,
)

ELONGATION_RE = re.compile(r"([a-z])\1{2,}")
TOKEN_RE = re.compile(r"[a-z0-9]+")
EMOJI_RE = re.compile(
    "[\U0001F1E6-\U0001F1FF\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50\u2B55\u2B1B\u2B1C\u2300-\u23FF]"
)
SLANG_KEYS = frozenset(key for key, value in SLANG_DICT_V1.items() if key != value)
LABELS = ("negative", "neutral", "positive")

# Values printed in the paper, used as a check.
PAPER = {
    "SmSA Train": (11000, 31.24, 10.44, 58.33, 28.0, 0.00, 0.87, 16.90, 40.5, 0.0),
    "SmSA Valid": (1260, 31.27, 10.40, 58.33, 28.0, 0.00, 0.56, 19.21, 41.0, 0.0),
    "SmSA Test (ID)": (500, 40.80, 17.60, 41.60, 22.0, 0.00, 0.20, 34.80, 46.6, 0.0),
    "YouTube PP Tunas (OOD)": (700, 69.86, 23.00, 7.14, 9.0, 29.71, 8.43, 77.29, 46.9, 0.0),
}
COLUMNS = [
    "N", "Negative_pct", "Neutral_pct", "Positive_pct", "Median_Words",
    "Emoji_pct", "Elongation_pct", "Slang_pct", "Negation_P1_pct", "Negation_P2_pct",
]


def read_smsa(folder: Path, split: str) -> pd.DataFrame:
    for name in (f"{split}_preprocess.tsv", f"{split}.tsv"):
        path = folder / name
        if path.exists():
            return pd.read_csv(
                path, sep="\t", header=None, names=["text", "label"],
                quoting=csv.QUOTE_NONE, encoding="utf-8", keep_default_na=False,
            )
    raise FileNotFoundError(f"{split}_preprocess.tsv or {split}.tsv not found in {folder}")


def share(flags) -> float:
    flags = list(flags)
    return 100.0 * sum(flags) / len(flags)


def has_negation(text: str) -> bool:
    return any(token in NEGATION_WORDS for token in text.split())


def profile(frame: pd.DataFrame, with_p2: bool) -> list:
    raw = frame["text"].astype(str)
    p0 = raw.map(preprocess_p0)
    labels = frame["label"].str.strip().str.lower()
    unknown = set(labels) - set(LABELS)
    if unknown:
        raise ValueError(f"unexpected labels: {sorted(unknown)}")
    return [
        len(frame),
        *(share(labels == label) for label in LABELS),
        float(p0.map(lambda t: len(t.split())).median()),
        share(bool(EMOJI_RE.search(t)) for t in raw),
        share(bool(ELONGATION_RE.search(t)) for t in p0),
        share(any(token in SLANG_KEYS for token in TOKEN_RE.findall(t)) for t in p0),
        share(has_negation(preprocess_p1(t)) for t in raw),
        share(has_negation(preprocess_p2(t)) for t in raw) if with_p2 else float("nan"),
    ]


def matches(values: list, expected: tuple) -> bool:
    decimals = (0, 2, 2, 2, 1, 2, 2, 2, 1, 1)
    return all(
        value != value or abs(value - target) <= 0.5 * 10**-places + 1e-9
        for value, target, places in zip(values, expected, decimals)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smsa-dir", type=Path, required=True)
    parser.add_argument("--target-csv", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-p2", action="store_true")
    args = parser.parse_args()

    print(f"slang lexicon: {len(SLANG_DICT_V1)} entries, {len(SLANG_KEYS)} non-identity mappings")
    frames = {
        "SmSA Train": read_smsa(args.smsa_dir, "train"),
        "SmSA Valid": read_smsa(args.smsa_dir, "valid"),
        "SmSA Test (ID)": read_smsa(args.smsa_dir, "test"),
    }
    if args.target_csv:
        target = pd.read_csv(args.target_csv, encoding="utf-8-sig", keep_default_na=False)
        frames["YouTube PP Tunas (OOD)"] = target.rename(columns={"comment": "text"})[["text", "label"]]
    else:
        print("no --target-csv given: the YouTube row is skipped (its text is not public)")

    rows = {name: profile(frame, not args.skip_p2) for name, frame in frames.items()}
    table = pd.DataFrame.from_dict(rows, orient="index", columns=COLUMNS)
    table.index.name = "Dataset"
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.round(2).to_string())

    failed = [name for name, values in rows.items() if not matches(values, PAPER[name])]
    print("check against Table 2:", "all rows match" if not failed else f"mismatch in {failed}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table.round(4).to_csv(args.output, encoding="utf-8")
        print("written:", args.output)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
