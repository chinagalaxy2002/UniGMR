"""Generate fixed-positive QV-M²-GMR test rotations from upstream annotations."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

QV_REPRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(QV_REPRO))

from prepare_data import normalize_neg_row, resolve_mou_root


COMPOSITIONS = (320, 240, 160, 80, 0)
ROTATIONS_PER_COMPOSITION = 4
FIRST_SEED = 2026112300
NEGATIVES_PER_TEST = 320


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def write_rows(path, rows):
    write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def pair(row):
    return row["vid"], " ".join(row["query"].casefold().split())


def prepare(work_root, positive_labels, mou_root, output):
    annotations = work_root / "data/annotations"
    positives = [row for row in read_rows(annotations / "test.jsonl") if row["relevant_windows"]]
    if len(positives) != NEGATIVES_PER_TEST:
        raise ValueError(f"Expected 320 fixed QV-M²-GMR positives, got {len(positives)}")
    forbidden = {
        pair(row)
        for split in ("train", "val")
        for row in read_rows(annotations / f"{split}.jsonl")
    }
    forbidden.update(
        pair(row)
        for split in ("train", "val", "test")
        for row in read_rows(positive_labels / f"{split}.jsonl")
    )
    mou_root = resolve_mou_root(mou_root)
    pools = {}
    seen = set()
    for kind, directory in (("id", "indomain"), ("ood", "outofdomain")):
        pool = []
        for split in ("train", "val"):
            path = mou_root / directory / f"qvhl_{kind}_neg_{split}.jsonl"
            for raw in read_rows(path):
                key = pair(raw)
                if key in forbidden or key in seen:
                    continue
                if raw["relevant_windows"] not in ([], [[0, 0]]):
                    raise ValueError(f"Unexpected negative annotation in {path}: {raw['qid']}")
                seen.add(key)
                row = normalize_neg_row(raw)
                row.update(negative_type=kind, is_in_domain_neg=kind == "id")
                if kind == "ood":
                    row["qid"] = 200000 + int(raw["qid"])
                pool.append(row)
        if len(pool) < NEGATIVES_PER_TEST:
            raise ValueError(f"At least 320 eligible {kind.upper()} negatives are required, got {len(pool)}")
        pools[kind] = pool

    index = []
    union = {}
    for n_id in COMPOSITIONS:
        n_ood = NEGATIVES_PER_TEST - n_id
        for _ in range(ROTATIONS_PER_COMPOSITION):
            run = len(index)
            seed = FIRST_SEED + run
            rng = random.Random(seed)
            rows = positives + rng.sample(pools["id"], n_id) + rng.sample(pools["ood"], n_ood)
            rng.shuffle(rows)
            if len({row["qid"] for row in rows}) != len(rows) or len({pair(row) for row in rows}) != len(rows):
                raise ValueError(f"Duplicate qid or video–query pair in test {run + 1}")
            for row in rows:
                if union.setdefault(row["qid"], row) != row:
                    raise ValueError(f"Inconsistent annotation for qid {row['qid']}")
            name = f"sets/test_{run + 1:02}.jsonl"
            write_rows(output / name, rows)
            index.append(dict(file=name, seed=seed, id=n_id, ood=n_ood, sha256=digest(output / name)))

    write_rows(output / "union.jsonl", sorted(union.values(), key=lambda row: row["qid"]))
    manifest = dict(pools={kind: len(pool) for kind, pool in pools.items()}, unique=len(union), sets=index)
    write_text(output / "manifest.json", json.dumps(manifest, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--positive-labels", type=Path, required=True)
    parser.add_argument("--mou-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-reference", action="store_true", help="Require exact published split hashes.")
    args = parser.parse_args()
    output = args.output or args.work_root / "rotation20"
    manifest = prepare(args.work_root, args.positive_labels, args.mou_root, output)
    if args.verify_reference:
        expected = json.loads(Path(__file__).with_name("reference.json").read_text(encoding="utf-8"))
        if manifest != expected["manifest"] or digest(output / "union.jsonl") != expected["union_sha256"]:
            raise ValueError("Generated rotation files differ from the original evaluation. Check the annotation versions.")
    print(json.dumps({"output": str(output), "pools": manifest["pools"], "unique": manifest["unique"]}))


if __name__ == "__main__":
    main()
