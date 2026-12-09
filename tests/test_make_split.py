import csv
from collections import Counter

from scripts import make_split


def rows():
    counts = {"consultation": 35, "consultation_outcome": 35, "guidance": 30}
    return [
        {"id": f"{kind}-{n:02}", "document_type": kind}
        for kind, count in counts.items()
        for n in range(count)
    ]


def test_twenty_tuning_documents_stratified_by_type():
    split = make_split.make_split(rows())

    tuning = [r["document_type"] for r in rows() if split[r["id"]] == "tuning"]
    assert Counter(tuning) == make_split.TUNING_COUNTS
    assert Counter(split.values()) == {"tuning": 20, "heldout": 80}


def test_same_split_whatever_the_row_order():
    assert make_split.make_split(rows()) == make_split.make_split(rows()[::-1])


def test_saved_split_matches_the_manifest():
    def read(name):
        with (make_split.DATA_DIR / name).open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    saved = {row["id"]: row["split"] for row in read("split.csv")}

    assert saved == make_split.make_split(read("manifest.csv"))
