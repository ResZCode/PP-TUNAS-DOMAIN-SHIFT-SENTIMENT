#!/usr/bin/env python3
"""Verify the integrity of the target corpus (youtube_ood_gold_700.csv).

Usage:
    python scripts/verify_dataset_integrity.py path/to/youtube_ood_gold_700.csv

Checks: SHA-256 fingerprint, 700 rows, 700 unique comment IDs, 100 comments for
each of the seven media networks, class counts, and no empty comment text.
Standard library only. Exit code 0 = all checks passed, 1 = failed, 2 = no file.
"""

import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

EXPECTED_SHA256 = "ac92820284801931e667f96141e6c881523a8aac787f34b87f34d54cfe0b9b2a"
EXPECTED_ROWS = 700
EXPECTED_NETWORKS = {
    "Bisnis_Indonesia": 100, "Independen_Kreator": 100, "KG_Media": 100, "MNC_Group": 100,
    "Trans_Media": 100, "VIVA_Group": 100, "kumparan": 100,
}
EXPECTED_LABELS = {"negative": 489, "neutral": 161, "positive": 50}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_checks(path: Path) -> list:
    """Return a list of (check name, passed, detail)."""
    digest = sha256_file(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = {r["comment_id"] for r in rows}
    networks = dict(Counter(r["network_group"] for r in rows))
    labels = dict(Counter(r["label"].strip().lower() for r in rows))
    empty = sum(not r["comment"].strip() for r in rows)
    return [
        ("SHA-256", digest == EXPECTED_SHA256, digest),
        ("row count", len(rows) == EXPECTED_ROWS, str(len(rows))),
        ("unique comment_id", len(ids) == EXPECTED_ROWS, str(len(ids))),
        ("network distribution", networks == EXPECTED_NETWORKS, str(dict(sorted(networks.items())))),
        ("label distribution", labels == EXPECTED_LABELS, str(dict(sorted(labels.items())))),
        ("no empty text", empty == 0, f"{empty} empty"),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv_path", nargs="?", default="data/youtube_ood_gold_700.csv", type=Path)
    path = parser.parse_args().csv_path
    if not path.is_file():
        print(f"File not found: {path}", file=sys.stderr)
        return 2
    results = run_checks(path)
    for name, passed, detail in results:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    failed = sum(not passed for _, passed, _ in results)
    print("All checks passed." if not failed else f"{failed} check(s) failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
