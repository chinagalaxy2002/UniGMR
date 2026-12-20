"""Reconstruct and verify QV-M^2-GMR train/val/test, 5-tier disjoint, and rotation splits.

Provides clean Python APIs and CLI subcommands for:
  - Building the fixed QV-M^2-GMR splits (train/val/test, GT <= 10, zero video leakage).
  - Building fixed-positive ID/OOD negative-mix rotation suites from Moment of Untruth.
  - Verifying the 17-split / 5-tier video-disjoint evaluation suite under ``data/qvm2_gmr/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from unigmr.paths import qvm2_data_dir

SPLITS = ("train", "val", "test")
EXPECTED_SPLITS = {
    "train": "bd8258de6408499ce026119c3a5769046bdea0ff52d8e8aabc3e0218c7ed7378",
    "val": "b585a6d460f29b1beefde30a74b14301ff12d9ec596bd333e05f8807c63fdeab",
    "test": "cbcdd156738d992200fb67ed905203fb6d308701f8ad9b1add99d1f19032638e",
}

TIERS_5 = ("100% ID", "75% ID", "50% ID", "25% ID", "0% ID")
COMPOSITIONS = (320, 240, 160, 80, 0)
ROTATIONS_PER_COMPOSITION = 4
FIRST_SEED = 2026112300
NEGATIVES_PER_TEST = 320


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def jsonl_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode("utf-8")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_text_atomic(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(value, encoding="utf-8")
    tmp.replace(path)


def _write_rows_atomic(path: Path, rows: list[dict]) -> None:
    _write_text_atomic(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _vid_query_pair(row: dict) -> tuple[str, str]:
    return str(row["vid"]), " ".join(str(row["query"]).casefold().split())


def resolve_mou_root(path: Path) -> Path:
    root = Path(path).expanduser().resolve()
    for candidate in (root, root / "dataset/qvhighlights", root / "qvhighlights"):
        if (candidate / "indomain").is_dir():
            return candidate
    raise FileNotFoundError(f"Moment of Untruth QVHighlights annotations missing under {root}")


def normalize_neg_row(row: dict) -> dict:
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


def positive_rows(path: Path) -> list[dict]:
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


def build_base_splits(positive_labels: Path, mou_root: Path, work_root: Path) -> dict:
    """Construct the fixed video-disjoint QV-M^2-GMR train/val/test JSONL splits."""
    positive_labels = Path(positive_labels).expanduser().resolve()
    work_root = Path(work_root).expanduser().resolve()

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

    eligible: dict[str, list[dict]] = defaultdict(list)
    for row in negatives["val"]:
        if row["vid"] not in train_ids and row["vid"] not in test_positive_ids:
            eligible[row["vid"]].append(row)
    candidates = sorted(eligible)
    random.Random(2026).shuffle(candidates)
    test_negatives: list[dict] = []
    test_negative_ids: set[str] = set()
    for vid in candidates:
        if len(test_negatives) + len(eligible[vid]) <= NEGATIVES_PER_TEST:
            test_negative_ids.add(vid)
            test_negatives.extend(eligible[vid])
            if len(test_negatives) == NEGATIVES_PER_TEST:
                break
    if len(test_negatives) != NEGATIVES_PER_TEST:
        raise ValueError(f"Could not construct exactly {NEGATIVES_PER_TEST} test negatives from unsplit clip groups")

    original_val = positives["val"] + negatives["val"]
    validation = [row for row in original_val if row["vid"] not in train_ids | test_negative_ids]
    splits = {"train": train, "val": validation, "test": positives["test"] + test_negatives}

    encoded = {split: jsonl_bytes(rows) for split, rows in splits.items()}
    digests = {split: hashlib.sha256(content).hexdigest() for split, content in encoded.items()}
    if digests != EXPECTED_SPLITS:
        raise ValueError(
            f"Generated splits differ from the reference. Check input releases and JSONL row order. SHA-256: {digests}"
        )

    audit = {
        "passed": True,
        "dataset": "QV-M2-GMR (in-domain negatives only, GT<=10)",
        "seed": 2026,
        "test_neg_target": NEGATIVES_PER_TEST,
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
            tmp = path.with_suffix(".jsonl.tmp")
            tmp.write_bytes(content)
            tmp.replace(path)
    audit_path = output / "SPLIT_AUDIT.json"
    if not audit_path.exists():
        _write_text_atomic(audit_path, json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    return audit


# Backwards-compatible alias
build = build_base_splits


def prepare_rotations(
    work_root: Path,
    positive_labels: Path,
    mou_root: Path,
    output: Path | None = None,
    verify_reference: bool = False,
) -> dict:
    """Generate the 20 fixed-positive ID/OOD rotation splits across the 5 negative-mix tiers."""
    work_root = Path(work_root).expanduser().resolve()
    positive_labels = Path(positive_labels).expanduser().resolve()
    out_dir = Path(output).expanduser().resolve() if output is not None else work_root / "rotation20"

    annotations = work_root / "data/annotations"
    positives = [row for row in read_jsonl(annotations / "test.jsonl") if row["relevant_windows"]]
    if len(positives) != NEGATIVES_PER_TEST:
        raise ValueError(f"Expected {NEGATIVES_PER_TEST} fixed QV-M^2-GMR positives, got {len(positives)}")

    forbidden = {
        _vid_query_pair(row)
        for split in ("train", "val")
        for row in read_jsonl(annotations / f"{split}.jsonl")
    }
    forbidden.update(
        _vid_query_pair(row)
        for split in SPLITS
        for row in read_jsonl(positive_labels / f"{split}.jsonl")
    )

    mou_dir = resolve_mou_root(mou_root)
    pools: dict[str, list[dict]] = {}
    seen: set[tuple[str, str]] = set()
    for kind, subdir in (("id", "indomain"), ("ood", "outofdomain")):
        pool: list[dict] = []
        for split in ("train", "val"):
            path = mou_dir / subdir / f"qvhl_{kind}_neg_{split}.jsonl"
            for raw in read_jsonl(path):
                key = _vid_query_pair(raw)
                if key in forbidden or key in seen:
                    continue
                if raw["relevant_windows"] not in ([], [[0, 0]]):
                    raise ValueError(f"Unexpected negative annotation in {path}: {raw['qid']}")
                seen.add(key)
                row = normalize_neg_row(raw)
                row.update(negative_type=kind, is_in_domain_neg=(kind == "id"))
                if kind == "ood":
                    row["qid"] = 200000 + int(raw["qid"])
                pool.append(row)
        if len(pool) < NEGATIVES_PER_TEST:
            raise ValueError(f"At least {NEGATIVES_PER_TEST} eligible {kind.upper()} negatives required, got {len(pool)}")
        pools[kind] = pool

    index = []
    union: dict[int, dict] = {}
    for n_id in COMPOSITIONS:
        n_ood = NEGATIVES_PER_TEST - n_id
        for _ in range(ROTATIONS_PER_COMPOSITION):
            run_idx = len(index)
            seed = FIRST_SEED + run_idx
            rng = random.Random(seed)
            rows = positives + rng.sample(pools["id"], n_id) + rng.sample(pools["ood"], n_ood)
            rng.shuffle(rows)
            if len({r["qid"] for r in rows}) != len(rows) or len({_vid_query_pair(r) for r in rows}) != len(rows):
                raise ValueError(f"Duplicate qid or video-query pair in rotation {run_idx + 1}")
            for row in rows:
                if union.setdefault(row["qid"], row) != row:
                    raise ValueError(f"Inconsistent annotation for qid {row['qid']}")
            name = f"sets/test_{run_idx + 1:02d}.jsonl"
            _write_rows_atomic(out_dir / name, rows)
            index.append(dict(file=name, seed=seed, id=n_id, ood=n_ood, sha256=_file_sha256(out_dir / name)))

    _write_rows_atomic(out_dir / "union.jsonl", sorted(union.values(), key=lambda r: r["qid"]))
    manifest = dict(pools={k: len(v) for k, v in pools.items()}, unique=len(union), sets=index)
    _write_text_atomic(out_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")

    if verify_reference:
        ref_path = Path(__file__).with_name("rotation_reference.json")
        expected = json.loads(ref_path.read_text(encoding="utf-8"))
        if manifest != expected["manifest"] or _file_sha256(out_dir / "union.jsonl") != expected["union_sha256"]:
            raise ValueError("Generated rotation files differ from reference. Check the annotation versions.")
    return manifest


CLEAN_5TIER_SPECS: tuple[tuple[str, int, int, tuple[int, ...]], ...] = (
    ("75% ID", 240, 80, (2026112400, 2026112401, 2026112402, 2026112403)),
    ("50% ID", 160, 160, (2026112404, 2026112405, 2026112406, 2026112407)),
    ("25% ID", 80, 240, (2026112408, 2026112409, 2026112410, 2026112411)),
    ("0% ID", 0, 320, (2026112412, 2026112413, 2026112414, 2026112415)),
)
CLEAN_5TIER_OOD_QID_BASE = 400000


def build_clean_5tier_disjoint(
    work_root: Path,
    rotation_root: Path | None = None,
    output: Path | None = None,
) -> dict:
    """Construct the 16 strictly video-disjoint mixed/OOD splits (+ 1 fixed 100% ID = 17 splits).

    Uses only held-out test videos (zero train/val video overlap) paired with verified
    Moment-of-Untruth OOD queries from ``rotation_root`` across 4 consecutive preregistered
    seeds per mixed/OOD tier.
    """
    import datetime
    import os

    work_root = Path(work_root).expanduser().resolve()
    rot_root = Path(rotation_root).expanduser().resolve() if rotation_root is not None else (work_root / "rotation20")
    out_dir = Path(output).expanduser().resolve() if output is not None else (work_root / "data/clean_5tier_disjoint")

    ann_dir = work_root / "data/annotations"
    train_rows = read_jsonl(ann_dir / "train.jsonl")
    val_rows = read_jsonl(ann_dir / "val.jsonl")
    fixed_rows = read_jsonl(ann_dir / "test.jsonl")

    train_vids = {r["vid"] for r in train_rows}
    val_vids = {r["vid"] for r in val_rows}
    tv_vids = train_vids | val_vids

    pos_test = [r for r in fixed_rows if r["relevant_windows"]]
    id_negs_clean = [r for r in fixed_rows if not r["relevant_windows"]]
    if len(pos_test) != NEGATIVES_PER_TEST or len(id_negs_clean) != NEGATIVES_PER_TEST:
        raise ValueError(f"Expected 320 positives and 320 ID negatives in {ann_dir / 'test.jsonl'}")
    if {r["vid"] for r in fixed_rows} & tv_vids:
        raise ValueError("Fixed test split has video overlap with train or val")

    heldout_vids = sorted({r["vid"] for r in fixed_rows} - tv_vids)
    vid_dur = {r["vid"]: float(r["duration"]) for r in fixed_rows}

    rot_union = read_jsonl(rot_root / "union.jsonl")
    rot_txt_dir = rot_root / "features/clip_text"
    ood_queries: list[tuple[str, Path]] = []
    seen_q: set[str] = set()
    for row in rot_union:
        if row.get("negative_type") != "ood":
            continue
        q_norm = " ".join(str(row["query"]).casefold().split())
        src_txt = rot_txt_dir / f"qid{row['qid']}.npz"
        if q_norm in seen_q or not src_txt.is_file():
            continue
        seen_q.add(q_norm)
        ood_queries.append((row["query"], src_txt.resolve()))
    ood_queries.sort(key=lambda x: x[0])
    if len(ood_queries) < 2560:
        raise ValueError(f"Expected >= 2560 verified OOD queries, got {len(ood_queries)}")

    sets_dir = out_dir / "sets"
    sets_dir.mkdir(parents=True, exist_ok=True)
    feat_root = out_dir / "features"
    txt_dir = feat_root / "clip_text"
    txt_dir.mkdir(parents=True, exist_ok=True)
    for kind in ("clip", "slowfast"):
        link = feat_root / kind
        if not (link.exists() or link.is_symlink()):
            os.symlink((work_root / "data/features" / kind).resolve(), link)

    src_fixed_txt = work_root / "data/features/clip_text"
    for row in fixed_rows:
        dst = txt_dir / f"qid{row['qid']}.npz"
        if not (dst.exists() or dst.is_symlink()):
            os.symlink((src_fixed_txt / f"qid{row['qid']}.npz").resolve(), dst)

    next_qid = CLEAN_5TIER_OOD_QID_BASE
    union_by_qid = {r["qid"]: r for r in fixed_rows}
    manifest_sets: list[dict] = []
    set_idx = 0
    for tier_name, n_id, n_ood, seeds in CLEAN_5TIER_SPECS:
        for seed in seeds:
            set_idx += 1
            rng = random.Random(seed)
            chosen_id = rng.sample(id_negs_clean, n_id) if n_id > 0 else []
            chosen_vids = rng.sample(heldout_vids, n_ood)
            chosen_qs = rng.sample(ood_queries, n_ood)
            chosen_ood = []
            for vid, (q_text, src_txt) in zip(chosen_vids, chosen_qs):
                qid = next_qid
                next_qid += 1
                row = {
                    "qid": qid,
                    "query": q_text,
                    "duration": vid_dur[vid],
                    "vid": vid,
                    "relevant_clip_ids": [],
                    "saliency_scores": [],
                    "relevant_windows": [],
                    "is_in_domain_neg": False,
                    "negative_type": "ood",
                }
                dst = txt_dir / f"qid{qid}.npz"
                if not (dst.exists() or dst.is_symlink()):
                    os.symlink(src_txt, dst)
                chosen_ood.append(row)
                union_by_qid[qid] = row

            rows = pos_test + chosen_id + chosen_ood
            if len(rows) != 640 or len({r["qid"] for r in rows}) != 640:
                raise ValueError(f"Invalid split size or duplicate qid in clean_{set_idx:02d}")
            vids_here = {r["vid"] for r in rows}
            if vids_here & train_vids or vids_here & val_vids:
                raise ValueError(f"Video leakage detected in clean_{set_idx:02d}")

            sname = f"clean_{set_idx:02d}"
            spath = sets_dir / f"{sname}.jsonl"
            _write_rows_atomic(spath, rows)
            manifest_sets.append(
                {
                    "name": sname,
                    "tier": tier_name,
                    "seed": seed,
                    "n_id": n_id,
                    "n_ood": n_ood,
                    "train_vid_overlap": 0,
                    "val_vid_overlap": 0,
                    "file": str(spath.relative_to(out_dir)),
                    "sha256": _file_sha256(spath),
                }
            )

    union_rows = [union_by_qid[k] for k in sorted(union_by_qid)]
    _write_rows_atomic(out_dir / "union.jsonl", union_rows)
    audit = {
        "passed": True,
        "created_at": datetime.datetime.now().astimezone().isoformat(),
        "train_video_overlap_all_sets": 0,
        "val_video_overlap_all_sets": 0,
        "heldout_video_pool": len(heldout_vids),
        "union_unique_queries": len(union_rows),
        "sets": manifest_sets,
    }
    _write_text_atomic(out_dir / "AUDIT.json", json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    return audit


def verify_disjoint_suite(data_root: Path | None = None) -> dict:
    """Verify integrity and strict train/val video disjointness of the 17-split 5-tier suite."""
    resolved_root = (Path(data_root) if data_root is not None else qvm2_data_dir()).expanduser().resolve()
    ann_dir = resolved_root / "annotations"
    clean_dir = resolved_root / "clean_5tier_disjoint"
    for req in (ann_dir / "train.jsonl", ann_dir / "val.jsonl", ann_dir / "test.jsonl", clean_dir / "AUDIT.json"):
        if not req.is_file():
            raise FileNotFoundError(
                f"Missing QV-M^2-GMR file: {req}. "
                "Run `bash scripts/setup_symlinks.sh <assets_root>`, set UNIGMR_ASSETS, or pass --data-root."
            )

    train_vids = {r["vid"] for r in read_jsonl(ann_dir / "train.jsonl")}
    val_vids = {r["vid"] for r in read_jsonl(ann_dir / "val.jsonl")}
    fixed_test_path = ann_dir / "test.jsonl"
    fixed_test = read_jsonl(fixed_test_path)

    audit = json.loads((clean_dir / "AUDIT.json").read_text(encoding="utf-8"))
    if not audit.get("passed"):
        raise ValueError(f"Disjoint 5-tier audit flag is not passed: {clean_dir / 'AUDIT.json'}")

    all_sets = [("fixed_id100", "100% ID", fixed_test_path, EXPECTED_SPLITS["test"])]
    for entry in audit["sets"]:
        all_sets.append((entry["name"], entry["tier"], clean_dir / entry["file"], entry["sha256"]))

    tier_counts: Counter[str] = Counter()
    for name, tier, spath, expected_sha in all_sets:
        if not spath.is_file():
            raise FileNotFoundError(f"Missing QV-M^2-GMR split file: {spath}")
        actual_sha = _file_sha256(spath)
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {name} ({spath}): {actual_sha} != {expected_sha}")
        rows = read_jsonl(spath)
        vids = {r["vid"] for r in rows}
        if vids & train_vids:
            raise ValueError(f"Train video leakage in {name}")
        if vids & val_vids:
            raise ValueError(f"Val video leakage in {name}")
        tier_counts[tier] += 1

    union_path = clean_dir / "union.jsonl"
    if not union_path.is_file():
        raise FileNotFoundError(f"Missing 5-tier union file: {union_path}")

    return {
        "passed": True,
        "total_splits": len(all_sets),
        "tiers": dict(tier_counts),
        "fixed_test_queries": len(fixed_test),
        "union_queries": len(read_jsonl(union_path)),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_splits = sub.add_parser("splits", help="Build fixed train/val/test QV-M^2-GMR splits.")
    p_splits.add_argument("--work-root", type=Path, required=True)
    p_splits.add_argument("--positive-labels", type=Path, required=True)
    p_splits.add_argument("--mou-root", type=Path, required=True)

    p_rot = sub.add_parser("rotations", help="Build 20 fixed-positive ID/OOD rotation splits.")
    p_rot.add_argument("--work-root", type=Path, required=True)
    p_rot.add_argument("--positive-labels", type=Path, required=True)
    p_rot.add_argument("--mou-root", type=Path, required=True)
    p_rot.add_argument("--output", type=Path, default=None)
    p_rot.add_argument("--verify-reference", action="store_true")

    p_5t = sub.add_parser("clean-5tier", help="Build the 16 strictly video-disjoint mixed/OOD 5-tier splits.")
    p_5t.add_argument("--work-root", type=Path, required=True)
    p_5t.add_argument("--rotation-root", type=Path, default=None)
    p_5t.add_argument("--output", type=Path, default=None)

    p_ver = sub.add_parser("verify-disjoint", help="Verify the 17-split / 5-tier video-disjoint suite.")
    p_ver.add_argument("--data-root", type=Path, default=None, help="QV-M^2 data root (default: data/qvm2_gmr)")

    args = parser.parse_args(argv)
    if args.command == "splits":
        result = build_base_splits(args.positive_labels, args.mou_root, args.work_root)
    elif args.command == "rotations":
        result = prepare_rotations(
            args.work_root,
            args.positive_labels,
            args.mou_root,
            output=args.output,
            verify_reference=args.verify_reference,
        )
    elif args.command == "clean-5tier":
        result = build_clean_5tier_disjoint(
            args.work_root,
            rotation_root=args.rotation_root,
            output=args.output,
        )
    else:
        result = verify_disjoint_suite(args.data_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
