"""Checkpoint manifest (148 entries), symlink integrity, and strict=True loading tests."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import sys

import pytest

from unigmr.io import read_csv, read_jsonl
from unigmr.paths import (
    BACKBONES,
    CAPACITY_ABLATION_BACKBONES,
    DMMA_MASKS,
    QUERY_STYLES,
    QVM2_BACKBONES,
    REPO_ROOT,
    RESULTS_DIR,
    checkpoint_path,
    get_checkpoints_dir,
    get_data_dir,
    get_recorded_dir,
    label_path,
    resolve_asset,
)

pytestmark = pytest.mark.assets

EXPECTED_CHECKPOINT_GROUPS: tuple[str, ...] = (
    "baseline_original",
    "dmma_main",
    "dmma_geq_auroc",
    "baseline_geq_auroc",
    "dmma_joint_ft",
    "dmma_abc",
    "ablation_capacity_lbind",
    "ablation_sa_qd",
    "qvm2",
    "flashvtg",
    "amr",
    "amr_stage2",
)


def _run_py(code: str, *args: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Subprocess failed (rc={proc.returncode}) for args={args}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout.strip()


def test_symlinks_and_asset_directories_intact():
    data_dir = get_data_dir()
    ckpt_dir = get_checkpoints_dir()
    rec_dir = get_recorded_dir()

    assert data_dir.is_dir(), f"Missing data dir: {data_dir}"
    assert ckpt_dir.is_dir(), f"Missing checkpoints dir: {ckpt_dir}"
    assert rec_dir.is_dir(), f"Missing recorded dir: {rec_dir}"

    # Verify zero broken symlinks at top-level asset roots and checkpoint group dirs
    for root_name in ("data", "recorded"):
        p = REPO_ROOT / root_name
        if p.is_symlink():
            assert p.exists(), f"Broken symlink: {p} -> {p.readlink()}"

    for grp in EXPECTED_CHECKPOINT_GROUPS:
        gpath = ckpt_dir / grp
        assert gpath.exists() and gpath.is_dir(), f"Missing or broken checkpoint group: {gpath}"


def test_checkpoints_manifest_148_entries_and_exact_sizes():
    manifest_path = RESULTS_DIR / "checkpoints_manifest.csv"
    rows = read_csv(manifest_path)
    assert len(rows) == 148, f"Expected 148 manifest entries, got {len(rows)}"

    artifacts = [r["artifact"] for r in rows]
    assert len(artifacts) == len(set(artifacts)), "Duplicate artifact paths in checkpoints_manifest.csv"

    # Check all 9 DETR backbones + flashvtg are represented
    backbones_in_manifest = {r["backbone"] for r in rows}
    assert set(BACKBONES).issubset(backbones_in_manifest)
    assert "flashvtg" in backbones_in_manifest

    # Verify every single artifact exists and matches exact byte count
    for row in rows:
        p = resolve_asset(row["artifact"], must_exist=True)
        expected_bytes = int(row["bytes"])
        actual_bytes = p.stat().st_size
        assert actual_bytes == expected_bytes, (
            f"Byte mismatch for {row['artifact']}: actual={actual_bytes}, expected={expected_bytes}"
        )
        assert len(row["sha256"]) == 64


def test_soccer_gmr_splits_present_and_valid():
    expected_counts = {
        "val": 465,
        "test_standard": 1036,
        "test_full": 2970,
    }
    for split in ("train", "val", "test_standard", "test_full", *QUERY_STYLES):
        lp = label_path(split)
        assert lp.is_file(), f"Missing split label file: {lp}"
        records = read_jsonl(lp)
        qids = [r["qid"] for r in records]
        assert len(qids) > 0
        assert len(qids) == len(set(qids)), f"Duplicate qids in split {split}"
        if split in expected_counts:
            assert len(qids) == expected_counts[split], f"Split {split} count mismatch"


def test_strict_load_all_nine_detr_backbones_and_stage2_variants():
    """Verify strict=True loading in isolated per-backbone subprocesses across all 9 DETR backbones."""
    # Each subprocess loads multiple variants for ONE backbone (isolated vendor namespace per backbone).
    worker_code = """
import sys
from unigmr.checkpoint import load_trained_model
from unigmr.paths import checkpoint_path

bb = sys.argv[1]
variants = [
    ("baseline", None, False),
    ("dmma", None, False),
    ("dmma", "dmma_geq", False),
    ("baseline", "baseline_geq", False),
    ("joint_ft", None, True),
    ("sa_qd", None, False),
]
if bb == "amr":
    variants.extend([
        ("amr_pretrain_baseline", None, False),
        ("amr_pretrain_dmma", None, False),
        ("amr_pretrain_abc-A", None, False),
        ("amr_pretrain_sa_qd", None, False),
        ("abc-A", None, False),
        ("abc-AB", None, False),
        ("abc-AC", None, False),
        ("abc-BC", None, False),
    ])

for method, head, is_jft in variants:
    base_p = checkpoint_path(bb, method, must_exist=True)
    head_p = checkpoint_path(bb, head, must_exist=True) if head else None
    exp = method if method.startswith("abc-") else None
    model, cfg = load_trained_model(
        bb, base_p, head_p, experiment=exp, device="cpu", verify_hash=True, is_joint_ft=is_jft
    )
    if bb == "amr" and method.startswith("amr_pretrain_"):
        assert cfg["architecture"]["stage"] == "pretrain"
    elif bb == "amr":
        assert cfg["architecture"]["stage"] == "distill"
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params > 0
print(f"{bb}: {len(variants)} variants strict-loaded OK")
"""
    results: list[str] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_run_py, worker_code, bb): bb for bb in BACKBONES}
        for fut in as_completed(futs):
            results.append(fut.result())
    assert len(results) == 9


def test_strict_load_dmma_abc_and_capacity_lbind_ablations():
    """Verify strict=True loading for all 8 DMMA ABC masks and all 12 Table 2(b)/S2 checkpoints."""
    worker_code = """
import sys
from unigmr.checkpoint import load_trained_model
from unigmr.modules import ZeroInitMLPShell
from unigmr.paths import checkpoint_path

bb = sys.argv[1]
methods = sys.argv[2].split(",")
for method in methods:
    ckpt_p = checkpoint_path(bb, method, must_exist=True)
    exp = method if method.startswith("abc-") else None
    model, cfg = load_trained_model(bb, ckpt_p, experiment=exp, device="cpu")
    if method == "mlp_adapter":
        assert any(isinstance(m, ZeroInitMLPShell) for m in model.modules())
    assert sum(p.numel() for p in model.parameters()) > 0
print(f"{bb}: {len(methods)} ablation ckpts strict-loaded OK")
"""
    jobs: list[tuple[str, list[str]]] = [
        # All 8 masks including sim_detr's dedicated 200-ep abc-ABC checkpoint
        ("sim_detr", [f"abc-{m}" for m in DMMA_MASKS]),
        # All 4 Table 2(b) controls + representative ABC masks across the 3 capacity-ablation backbones
        (
            "moment_detr",
            ["abc-none", "abc-A", "abc-B", "abc-C", "abc-AB", "abc-AC", "abc-BC", "mlp_adapter", "rtr_noloss", "dmma_noloss", "baseline_native_lbind"],
        ),
        (
            "qd_detr",
            ["abc-none", "abc-A", "abc-AC", "abc-BC", "mlp_adapter", "rtr_noloss", "dmma_noloss", "baseline_native_lbind"],
        ),
        (
            "bam_detr",
            ["abc-none", "abc-A", "abc-AB", "abc-BC", "mlp_adapter", "rtr_noloss", "dmma_noloss", "baseline_native_lbind"],
        ),
    ]
    assert set(CAPACITY_ABLATION_BACKBONES) == {"moment_detr", "qd_detr", "bam_detr"}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run_py, worker_code, bb, ",".join(ms)) for bb, ms in jobs]
        for fut in as_completed(futs):
            fut.result()


def test_strict_load_qvm2_all_twelve_checkpoints():
    """Verify strict=True loading for all 12 QV-M^2-GMR Stage-1 + Stage-2 GEQ checkpoints."""
    worker_code = """
import copy, sys
from unigmr import checkpoint as ck
from unigmr.backbones.registry import get_spec
from unigmr.paths import checkpoint_path
from unigmr.qvm2.train_stage1 import build_qvm2_backbone
from unigmr.training.stage2_geq import FrozenGEQ

bb = sys.argv[1]
spec = get_spec(bb)
for method in ("baseline", "dmma"):
    s1_p = checkpoint_path(bb, f"qvm2_stage1_{method}", must_exist=True)
    s2_p = checkpoint_path(bb, f"qvm2_stage2_{method}", must_exist=True)
    saved_s1 = ck.load(s1_p, allow_legacy=False)
    saved_s2 = ck.load(s2_p, allow_legacy=False)
    cfg = copy.deepcopy(saved_s1["config"])
    base, _ = build_qvm2_backbone(cfg, "cpu")
    base.load_state_dict(saved_s1["model"], strict=True)
    wrapped = FrozenGEQ(base, spec)
    wrapped.geq.load_state_dict(saved_s2["geq"], strict=True)
    wrapped.close()
print(f"qvm2 {bb}: 4/4 checkpoints strict-loaded OK")
"""
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_run_py, worker_code, bb) for bb in QVM2_BACKBONES]
        for fut in as_completed(futs):
            fut.result()


def test_strict_load_flashvtg_baseline_and_geq_with_digest():
    """Verify strict=True loading and SHA-256 base-freeze digest for FlashVTG-GMR."""
    worker_code = """
import torch
from unigmr.flashvtg.runner import DEFAULT_FLASHVTG_CFG, FrozenFlashVTGGEQ, build_flashvtg_base, state_digest
from unigmr.io import sha256
from unigmr.paths import checkpoint_path

base_p = checkpoint_path("flashvtg", "flashvtg_baseline", must_exist=True)
geq_p = checkpoint_path("flashvtg", "flashvtg_geq", must_exist=True)
base, _, _ = build_flashvtg_base(base_p, DEFAULT_FLASHVTG_CFG, device="cpu")
wrapped = FrozenFlashVTGGEQ(base)
geq_state = torch.load(geq_p, map_location="cpu", weights_only=False)
assert geq_state["baseline_sha256"] == sha256(base_p)
assert geq_state["baseline_state_sha256"] == state_digest(base)
wrapped.geq.load_state_dict(geq_state["geq"], strict=True)
geq_params = sum(p.numel() for p in wrapped.geq.parameters())
assert round(geq_params / 1e6, 2) == 2.11
wrapped.close()
print(f"flashvtg strict-loaded OK (GEQ={geq_params:,} params)")
"""
    out = _run_py(worker_code)
    assert "flashvtg strict-loaded OK" in out
