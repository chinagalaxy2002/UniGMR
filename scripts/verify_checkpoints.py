#!/usr/bin/env python3
"""Verify checkpoint manifest integrity (148 checkpoints), data splits, and optional quick parity.

Validates:
  1. Every artifact listed in `results/checkpoints_manifest.csv` exists and matches exact byte size
     (plus SHA-256 digest when `--sha256` is passed).
  2. Soccer-GMR label splits (`stage2_train`, `val`, `test_standard`, `test_full`, and query styles)
     are present and have non-empty unique `qid` entries.
  3. Optional `--quick-parity`: loads representative checkpoints across diverse families
     (Baseline `.ckpt`, `+DMMA`, `DMMA+GEQ`, `ABC`, `AMR 2-stage`) strictly with `strict=True`
     in isolated per-backbone subprocesses.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from unigmr.io import read_csv, read_jsonl, sha256
from unigmr.paths import QUERY_STYLES, RESULTS_DIR, label_path, resolve_asset


def check_file(path: Path, expected_bytes: int | None = None, expected_sha: str | None = None) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing artifact: {path}")
    if expected_bytes is not None and path.stat().st_size != expected_bytes:
        raise ValueError(f"Byte size mismatch for {path}: got {path.stat().st_size}, expected {expected_bytes}")
    if expected_sha is not None:
        actual = sha256(path)
        if actual != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {path}: got {actual}, expected {expected_sha}")


def run_quick_parity(device: str = "cpu") -> None:
    """Strictly load representative checkpoints across 5 distinct families in isolated subprocesses."""
    probes = [
        ("moment_detr", "baseline", None),
        ("bam_detr", "dmma", "dmma_geq"),
        ("qd_detr", "abc-A", None),
        ("amr", "dmma", "dmma_geq"),
        ("sim_detr", "joint_ft", None),
    ]
    code = (
        "import sys; "
        "from unigmr.checkpoint import load_trained_model; "
        "from unigmr.paths import checkpoint_path; "
        "bb, m, h = sys.argv[1], sys.argv[2], sys.argv[3]; "
        "base_p = checkpoint_path(bb, m, must_exist=True); "
        "head_p = checkpoint_path(bb, h, must_exist=True) if h != 'none' else None; "
        "exp = m if m.startswith('abc-') else None; "
        "model, cfg = load_trained_model(bb, base_p, head_p, experiment=exp, device=sys.argv[4], is_joint_ft=(m=='joint_ft')); "
        "n = sum(p.numel() for p in model.parameters()); "
        "model.close() if hasattr(model, 'close') else None; "
        "print(f'  [parity PASS] {bb:11s} {m:10s} (head={h}): {n:,} params')"
    )
    for bb, method, head in probes:
        subprocess.run(
            [sys.executable, "-c", code, bb, method, head or "none", device],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=RESULTS_DIR / "checkpoints_manifest.csv",
        help="Path to checkpoints manifest CSV (default: results/checkpoints_manifest.csv)",
    )
    parser.add_argument("--sha256", action="store_true", help="Compute and verify full SHA-256 hashes")
    parser.add_argument("--quick-parity", action="store_true", help="Strictly load representative checkpoints across families")
    parser.add_argument("--device", default="cpu", help="Device for --quick-parity loading checks")
    args = parser.parse_args()

    manifest_rows = read_csv(args.manifest)
    if not manifest_rows:
        raise ValueError(f"Empty checkpoint manifest: {args.manifest}")

    for row in manifest_rows:
        artifact_path = resolve_asset(row["artifact"], must_exist=True)
        expected_bytes = int(row["bytes"]) if row.get("bytes") else None
        expected_sha = row["sha256"] if (args.sha256 and row.get("sha256")) else None
        check_file(artifact_path, expected_bytes=expected_bytes, expected_sha=expected_sha)

    split_counts: dict[str, int] = {}
    for split in ("train", "val", "test_standard", "test_full", *QUERY_STYLES):
        lp = label_path(split)
        if not lp.is_file():
            raise FileNotFoundError(f"Missing label split {split!r}: {lp}")
        records = read_jsonl(lp)
        qids = [r["qid"] for r in records]
        if not qids or len(qids) != len(set(qids)):
            raise ValueError(f"Empty or duplicate qids in {lp}")
        split_counts[split] = len(qids)

    print(
        f"[verify] Verified {len(manifest_rows)} checkpoints (sha256={args.sha256}) "
        f"and {len(split_counts)} Soccer-GMR splits: {split_counts}",
        flush=True,
    )

    if args.quick_parity:
        print("[verify] Running quick strict-load parity checks...", flush=True)
        run_quick_parity(device=args.device)
        print("[verify] All quick-parity checks PASSED.", flush=True)


if __name__ == "__main__":
    main()
