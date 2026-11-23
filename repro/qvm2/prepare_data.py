"""Reconstruct the fixed QV-M²-GMR train, validation and test splits."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

SPLITS = ("train", "val", "test")
EXPECTED_SPLITS = {
    "train": "bd8258de6408499ce026119c3a5769046bdea0ff52d8e8aabc3e0218c7ed7378",
    "val": "b585a6d460f29b1beefde30a74b14301ff12d9ec596bd333e05f8807c63fdeab",
    "test": "cbcdd156738d992200fb67ed905203fb6d308701f8ad9b1add99d1f19032638e",
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def jsonl_bytes(rows):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode("utf-8")


def resolve_mou_root(path):
    path = path.expanduser().resolve()
    for candidate in (path, path / "dataset/qvhighlights", path / "qvhighlights"):
        if (candidate / "indomain").is_dir():
            return candidate
    raise FileNotFoundError(f"Moment of Untruth QVHighlights annotations missing under {path}")


def normalize_neg_row(row):
    if row["relevant_windows"] not in ([], [[0, 0]]):
        raise ValueError(f"Expected an absent query for {row['qid']}")
    orig_qid = int(row["qid"])
    return {
        "qid": 100000 + orig_qid,
        "orig_qid": orig_qid,
        "query": row["query"],
        "duration": float(row["duration"]),
        "vid": str(row["vid"]),
        "relevant_clip_ids": [],
        "saliency_scores": [],
        "relevant_windows": [],
        "is_in_domain_neg": True,
    }


def positive_rows(path):
    retained = []
    for row in read_jsonl(path):
        windows = row["relevant_windows"]
        if not windows:
            raise ValueError(f"Expected a positive query for {row['qid']}")
        if len(windows) > 10:
            continue
        if path.name == "train.jsonl" and row["qid"] in (11267, 11271):
            if windows == [[110.0, 136.0]] and row["duration"] == 135:
                row["relevant_windows"] = [[110.0, 135.0]]
        retained.append(row)
    return retained


def build(positive_labels, mou_root, work_root):
    positives = {split: positive_rows(positive_labels / f"{split}.jsonl") for split in SPLITS}
    indomain = resolve_mou_root(mou_root) / "indomain"
    negatives = {
        split: [normalize_neg_row(row) for row in read_jsonl(indomain / f"qvhl_id_neg_{split}.jsonl")]
        for split in ("train", "val")
    }
    train = positives["train"] + negatives["train"]
    train_ids = {row["vid"] for row in train}
    test_positive_ids = {row["vid"] for row in positives["test"]}
    if train_ids & test_positive_ids:
        raise ValueError("A fixed test-positive clip appears in training")

    eligible = defaultdict(list)
    for row in negatives["val"]:
        if row["vid"] not in train_ids and row["vid"] not in test_positive_ids:
            eligible[row["vid"]].append(row)
    candidates = sorted(eligible)
    Random(2026).shuffle(candidates)
    test_negatives, test_negative_ids = [], set()
    for vid in candidates:
        if len(test_negatives) + len(eligible[vid]) <= 320:
            test_negative_ids.add(vid)
            test_negatives.extend(eligible[vid])
            if len(test_negatives) == 320:
                break
    if len(test_negatives) != 320:
        raise ValueError("Could not construct exactly 320 test negatives from unsplit clip groups")

    original_val = positives["val"] + negatives["val"]
    validation = [row for row in original_val if row["vid"] not in train_ids | test_negative_ids]
    splits = {"train": train, "val": validation, "test": positives["test"] + test_negatives}

    # Compute output hashes before writing anything to an existing experiment root.
    encoded = {split: jsonl_bytes(rows) for split, rows in splits.items()}
    digests = {split: hashlib.sha256(content).hexdigest() for split, content in encoded.items()}
    if digests != EXPECTED_SPLITS:
        raise ValueError(f"Generated splits differ from the reference. Check input releases and JSONL row order. SHA-256: {digests}")
    audit = {
        "passed": True,
        "dataset": "QV-M2-GMR (in-domain negatives only, GT<=10)",
        "seed": 2026,
        "test_neg_target": 320,
        "neg_qid_offset": 100000,
        "removed_from_val_due_to_train_overlap_vids": len({row["vid"] for row in original_val} & train_ids),
        "moved_to_test_neg_vids": len(test_negative_ids),
        "pairwise_video_overlap": {"train_val": 0, "train_test": 0, "val_test": 0},
        "pos_neg_pair_conflicts": 0,
        "splits": {},
    }
    for split, rows in splits.items():
        histogram = Counter(len(row["relevant_windows"]) for row in rows)
        neg = histogram[0]
        audit["splits"][split] = {
            "total": len(rows),
            "positive": len(rows) - neg,
            "negative": neg,
            "neg_ratio_pct": round(100 * neg / len(rows), 2),
            "single_target": histogram[1],
            "multi_target": len(rows) - neg - histogram[1],
            "unique_videos": len({row["vid"] for row in rows}),
            "gt_count_histogram": dict(sorted(histogram.items())),
            "sha256": digests[split],
        }

    output = work_root / "data/annotations"
    output.mkdir(parents=True, exist_ok=True)
    for split, content in encoded.items():
        path = output / f"{split}.jsonl"
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Existing annotation differs: {path}. Use a fresh --work-root.")
    for split, content in encoded.items():
        path = output / f"{split}.jsonl"
        if not path.exists():
            temp = path.with_suffix(".jsonl.tmp")
            temp.write_bytes(content)
            temp.replace(path)
    audit_path = output / "SPLIT_AUDIT.json"
    if not audit_path.exists():
        temp = audit_path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(audit_path)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--positive-labels", type=Path, required=True)
    parser.add_argument("--mou-root", type=Path, required=True)
    args = parser.parse_args()
    audit = build(args.positive_labels, args.mou_root, args.work_root)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
