"""Split the documents into 20 for tuning and 80 held back.

Usage: python scripts/make_split.py

Prompts may only be tuned on the tuning documents. The held-back ones stay
untouched until the final evaluation.
"""

import csv
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEED = 42
TUNING_COUNTS = {"consultation": 7, "consultation_outcome": 7, "guidance": 6}


def make_split(rows: list[dict]) -> dict[str, str]:
    """{document id: 'tuning' or 'heldout'}, with the same share of each type."""
    tuning = set()
    for document_type, wanted in TUNING_COUNTS.items():
        # sorted, so the order of the manifest cannot change the choice
        ids = sorted(row["id"] for row in rows if row["document_type"] == document_type)
        tuning.update(random.Random(SEED).sample(ids, wanted))
    return {row["id"]: "tuning" if row["id"] in tuning else "heldout" for row in rows}


def main() -> None:
    with (DATA_DIR / "manifest.csv").open(encoding="utf-8", newline="") as file:
        split = make_split(list(csv.DictReader(file)))
    with (DATA_DIR / "split.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "split"])
        writer.writerows(sorted(split.items()))
    counts = {name: list(split.values()).count(name) for name in ("tuning", "heldout")}
    print(f"Wrote data/split.csv: {counts}")


if __name__ == "__main__":
    main()
