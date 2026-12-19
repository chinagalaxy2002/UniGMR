"""Live end-to-end parity: refactored scripts/APIs vs. ``results/*.csv`` and v16 paper tables.

All outputs are written to a pytest temporary directory (outside the repository) and the
repository working tree is verified to be untouched at the end of the module.

Runtime (2x RTX 3090, ``--jobs-per-device 4``): Table 1 ~ a few minutes; S3(b) probing,
QV-M^2 17-split and FlashVTG evaluation add a few more minutes each.  Set
``UNIGMR_SKIP_LIVE=1`` to skip, or ``UNIGMR_TEST_DEVICES`` / ``UNIGMR_TEST_JOBS_PER_DEVICE``
to change the GPU layout.
"""
from __future__ import annotations

import csv
from pathlib import Path
import subprocess
import sys

import pytest

from unigmr.io import read_csv
from unigmr.paths import REPO_ROOT, RESULTS_DIR

PY = sys.executable
SCRIPTS = REPO_ROOT / "scripts"
TOL = 0.03  # results CSVs are rounded to 2 decimals

# v16 main paper Table 1, 9-backbone macro rows (mAP, M.AP, N-Acc, G@1, G-AUC)
PAPER_TABLE1_MACRO: dict[str, dict[str, tuple[float, ...]]] = {
    "Baseline": {"std": (15.23, 16.75, 33.76, 26.22, 35.51), "full": (13.62, 12.51, 35.99, 26.28, 34.13)},
    "+ DMMA": {"std": (18.18, 19.81, 38.01, 29.51, 37.02), "full": (16.76, 15.63, 41.79, 29.98, 35.76)},
    "UniGMR": {"std": (18.18, 19.81, 42.82, 31.70, 37.06), "full": (16.76, 15.63, 46.18, 31.95, 35.96)},
}
T1_COLS = ("mAP", "M_AP", "N_Acc", "G1", "G_AUC")

# v16 supplement Table S5 (AUROC, mAP) on Soccer-GMR Standard
PAPER_TABLE_S5: dict[str, tuple[float, float]] = {
    "TimeChat-7B": (50.85, 0.49),
    "TRACE-7B": (50.00, 1.40),
    "Qwen3-VL-4B (ZS)": (47.66, 2.15),
    "Qwen3-VL-4B (GRPO)": (53.21, 2.91),
    "VideoJev-4B": (64.18, 1.98),
    "Video-ORA-4B": (62.44, 1.61),
    "TimeLens2-4B": (58.79, 1.79),
    "UVCOM+UniGMR": (79.11, 19.29),
    "AMR+UniGMR": (76.83, 21.43),
    "BAM+UniGMR": (77.99, 23.76),
}

# v16 main paper Table 3(b) FlashVTG-GMR (N-Acc, G@1, G-AUC), Full-Decodable
PAPER_TABLE3B: dict[str, tuple[float, float, float]] = {
    "Baseline": (43.16, 31.97, 36.31),
    "+ Stage-2": (44.43, 32.29, 36.64),
}

# v16 Table 3(a) UniGMR rows (mAP, M.AP, N-Acc, G@1, G-AUC) and 17-split macro
PAPER_TABLE3A_UNIGMR: dict[str, tuple[float, ...]] = {
    "moment_detr": (16.81, 13.03, 85.28, 50.96, 47.79),
    "cg_detr": (28.73, 24.70, 89.28, 55.72, 52.17),
    "sim_detr": (33.37, 28.32, 90.74, 57.55, 54.61),
}


def _run(cmd: list[str], timeout: int = 3600) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(REPO_ROOT))
    if proc.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT (tail):\n{proc.stdout[-4000:]}\nSTDERR (tail):\n{proc.stderr[-4000:]}"
        )
    return proc


def _compare(got: dict, ref: dict, cols, label: str, tol: float = TOL) -> list[str]:
    bad = []
    for col in cols:
        g, r = float(got[col]), float(ref[col])
        if abs(g - r) > tol:
            bad.append(f"{label} {col}: got {g:.2f} vs ref {r:.2f} (diff {abs(g - r):.2f})")
    return bad


def _snapshot_repo() -> tuple[str, frozenset[str]]:
    status = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=all"],
        capture_output=True, text=True, check=True,
    ).stdout
    runs = REPO_ROOT / "runs"
    run_files = frozenset(str(p.relative_to(REPO_ROOT)) for p in runs.rglob("*")) if runs.exists() else frozenset()
    return status, run_files


# ---------------------------------------------------------------------------
# Static (CPU-only) consistency checks of the published result CSVs
# ---------------------------------------------------------------------------


def test_results_table1_macro_matches_v16_paper():
    rows = {(r["backbone"], r["method"]): r for r in read_csv(RESULTS_DIR / "table1_soccer_gmr_9bb.csv")}
    for method, splits in PAPER_TABLE1_MACRO.items():
        row = rows[("macro_9bb", method)]
        for split, values in splits.items():
            for col, ref in zip(T1_COLS, values):
                assert float(row[f"{split}_{col}"]) == pytest.approx(ref, abs=0.005), (method, split, col)
    # 9 backbones x 3 methods + 3 macro rows
    assert len(rows) == 30


def test_results_table1_macro_is_mean_of_backbones():
    rows = read_csv(RESULTS_DIR / "table1_soccer_gmr_9bb.csv")
    for method in PAPER_TABLE1_MACRO:
        per_bb = [r for r in rows if r["method"] == method and r["backbone"] != "macro_9bb"]
        assert len(per_bb) == 9
        macro = next(r for r in rows if r["method"] == method and r["backbone"] == "macro_9bb")
        for split in ("std", "full"):
            for col in T1_COLS:
                mean = sum(float(r[f"{split}_{col}"]) for r in per_bb) / 9.0
                assert abs(mean - float(macro[f"{split}_{col}"])) <= 0.011, (method, split, col, mean)


def test_results_table_s5_and_3b_match_v16_paper():
    s5 = {r["method"]: r for r in read_csv(RESULTS_DIR / "table_s5_video_mllm.csv")}
    assert set(s5) == set(PAPER_TABLE_S5)
    for method, (auroc, m_ap) in PAPER_TABLE_S5.items():
        assert float(s5[method]["AUROC"]) == pytest.approx(auroc, abs=0.005)
        assert float(s5[method]["mAP"]) == pytest.approx(m_ap, abs=0.005)

    t3b = {r["method"]: r for r in read_csv(RESULTS_DIR / "table3b_flashvtg_gmr.csv")}
    for method, vals in PAPER_TABLE3B.items():
        for col, ref in zip(("N_Acc", "G1", "G_AUC"), vals):
            assert float(t3b[method][col]) == pytest.approx(ref, abs=0.005)


# ---------------------------------------------------------------------------
# CLI / wrapper sanity (CPU-only)
# ---------------------------------------------------------------------------

SCRIPT_NAMES = (
    "run_table1_main.py",
    "run_table2_ablations.py",
    "run_table3_transfer.py",
    "run_supp_diagnostics.py",
    "run_supp_benchmarks.py",
    "generate_figures.py",
    "verify_checkpoints.py",
)
CLI_SUBCOMMANDS = ("train", "eval", "fuse", "table", "diagnose", "latency", "visualize", "verify")


@pytest.mark.parametrize("script", SCRIPT_NAMES)
def test_script_help(script: str):
    out = _run([PY, str(SCRIPTS / script), "--help"], timeout=300)
    assert "usage" in out.stdout.lower()
    assert "Traceback" not in out.stderr


def test_cli_help_all_subcommands():
    out = _run([PY, "-m", "unigmr.cli", "--help"], timeout=300)
    for sub in CLI_SUBCOMMANDS:
        assert sub in out.stdout
        sub_out = _run([PY, "-m", "unigmr.cli", sub, "--help"], timeout=300)
        assert "usage" in sub_out.stdout.lower()


def test_reproduce_sh_sanity():
    script = REPO_ROOT / "reproduce.sh"
    assert script.stat().st_mode & 0o111, "reproduce.sh must be executable"
    _run(["bash", "-n", str(script)], timeout=60)
    help_out = _run(["bash", str(script), "help"], timeout=60)
    for cmd in ("setup", "verify", "table1", "table2", "table3", "supp-diagnostics", "supp-benchmarks", "figures"):
        assert cmd in help_out.stdout
    bad = subprocess.run(["bash", str(script), "no-such-command"], capture_output=True, text=True)
    assert bad.returncode == 2
    # Wrapper must dispatch to the scripts with the documented flags
    t1_help = subprocess.run(
        ["bash", str(script), "table1", "--help"], capture_output=True, text=True,
        env={**__import__("os").environ, "UNIGMR_PYTHON": PY},
    )
    assert t1_help.returncode == 0 and "--jobs-per-device" in t1_help.stdout


# ---------------------------------------------------------------------------
# Live GPU evaluation
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def repo_snapshot():
    return _snapshot_repo()


@pytest.fixture(scope="module")
def table1_dir(tmp_path_factory, test_devices, jobs_per_device, repo_snapshot) -> Path:
    out = tmp_path_factory.mktemp("table1_live")
    _run(
        [
            PY, str(SCRIPTS / "run_table1_main.py"),
            "--devices", ",".join(test_devices),
            "--jobs-per-device", str(jobs_per_device),
            "--output", str(out),
            "--verify",
        ],
        timeout=5400,
    )
    return out


@pytest.mark.assets
@pytest.mark.gpu
@pytest.mark.live
def test_live_table1_all_nine_backbones_parity(table1_dir: Path):
    got = {(r["backbone"], r["method"]): r for r in read_csv(table1_dir / "table1_soccer_gmr_9bb.csv")}
    ref = {(r["backbone"], r["method"]): r for r in read_csv(RESULTS_DIR / "table1_soccer_gmr_9bb.csv")}
    assert set(got) == set(ref), f"Row keys differ: {set(got) ^ set(ref)}"
    cols = [f"{s}_{c}" for s in ("std", "full") for c in T1_COLS]
    mismatches: list[str] = []
    for key in ref:
        mismatches += _compare(got[key], ref[key], cols, str(key))
    assert not mismatches, "Table 1 live parity mismatches:\n" + "\n".join(mismatches)
    # Independent check against v16 paper macro numbers
    for method, splits in PAPER_TABLE1_MACRO.items():
        row = got[("macro_9bb", method)]
        for split, values in splits.items():
            for col, val in zip(T1_COLS, values):
                assert abs(float(row[f"{split}_{col}"]) - val) <= TOL, (method, split, col)
    # Fusion fitted live on validation must be non-negative & val-only
    for bb_dir in (table1_dir / "preds" / "dmma_pair").iterdir():
        fus = __import__("json").loads((bb_dir / "fusion_val.json").read_text())
        assert fus["w_dmma"] >= 0 and fus["w_geq"] >= 0 and fus["test_used"] is False


@pytest.mark.assets
@pytest.mark.gpu
@pytest.mark.live
def test_live_table_s5_video_mllm_and_unigmr(table1_dir: Path, tmp_path_factory, test_devices):
    out = tmp_path_factory.mktemp("s5_live")
    _run(
        [
            PY, str(SCRIPTS / "run_supp_benchmarks.py"),
            "--part", "s5",
            "--main-preds", str(table1_dir),
            "--devices", ",".join(test_devices),
            "--output", str(out),
            "--verify",
        ],
        timeout=1800,
    )
    got = {r["method"]: r for r in read_csv(out / "table_s5_video_mllm.csv")}
    mismatches = []
    for method, (auroc, m_ap) in PAPER_TABLE_S5.items():
        assert method in got, f"Missing Table S5 row {method!r}"
        mismatches += _compare(got[method], {"AUROC": auroc, "mAP": m_ap}, ("AUROC", "mAP"), method)
    assert not mismatches, "Table S5 mismatches:\n" + "\n".join(mismatches)


@pytest.mark.assets
@pytest.mark.gpu
@pytest.mark.live
def test_live_table_s3b_probing_fg_attention(tmp_path_factory, test_devices, jobs_per_device):
    """Run scripts/run_supp_diagnostics.py --part s3b --verify across GPUs and verify probing & parity."""
    import json
    from statistics import mean

    out = tmp_path_factory.mktemp("s3b_live")
    _run(
        [
            PY, str(SCRIPTS / "run_supp_diagnostics.py"),
            "--part", "s3b",
            "--devices", ",".join(test_devices),
            "--jobs-per-device", str(jobs_per_device),
            "--output", str(out),
            "--verify",
        ],
        timeout=3600,
    )
    report = json.loads((out / "supp_diagnostics_verification.json").read_text(encoding="utf-8"))
    assert report["table_s3b"]["passed"] is True and report["table_s3b"]["checked"] >= 90, report["table_s3b"]

    records = json.loads((out / "probing_3bb" / "probing_per_backbone.json").read_text(encoding="utf-8"))
    by_key = {(r["backbone"], r["split"], r["variant"]): r for r in records}
    backbones = ("moment_detr", "qd_detr", "bam_detr")

    # Exact 0.00 parity on unchanged converged checkpoints (M-DETR & QD-DETR) vs v16 Table S3(b) probing
    assert by_key[("moment_detr", "test_standard", "RTR w/o L_bind")]["FG_Top1"] == pytest.approx(8.67, abs=0.05)
    assert by_key[("moment_detr", "test_standard", "RTR w/o L_bind")]["FG_Act"] == pytest.approx(8.51, abs=0.05)
    assert by_key[("moment_detr", "test_standard", "Full DMMA")]["FG_Top1"] == pytest.approx(43.62, abs=0.05)
    assert by_key[("moment_detr", "test_standard", "Full DMMA")]["FG_Act"] == pytest.approx(38.95, abs=0.05)
    assert by_key[("qd_detr", "test_standard", "RTR w/o L_bind")]["FG_Top1"] == pytest.approx(16.22, abs=0.05)
    assert by_key[("qd_detr", "test_standard", "RTR w/o L_bind")]["FG_Act"] == pytest.approx(16.19, abs=0.05)
    assert by_key[("qd_detr", "test_standard", "Full DMMA")]["FG_Top1"] == pytest.approx(45.79, abs=0.05)
    assert by_key[("qd_detr", "test_standard", "Full DMMA")]["FG_Act"] == pytest.approx(40.04, abs=0.05)

    # Exact parity of 3-BB macro mAP / M.AP / SlotPrec vs results/table2b_s2_capacity_lbind_3bb.csv
    t2b = {(r["backbone"], r["method"]): r for r in read_csv(RESULTS_DIR / "table2b_s2_capacity_lbind_3bb.csv")}
    for variant in ("RTR w/o L_bind", "Full DMMA"):
        ref_row = t2b[("macro_3bb", variant)]
        for sp, pfx in (("test_standard", "std"), ("test_full", "full")):
            sub = [by_key[(bb, sp, variant)] for bb in backbones]
            assert round(mean(r["mAP"] for r in sub), 2) == pytest.approx(float(ref_row[f"{pfx}_mAP"]), abs=0.03)
            assert round(mean(r["M_AP"] for r in sub), 2) == pytest.approx(float(ref_row[f"{pfx}_M_AP"]), abs=0.03)
            assert round(mean(r["SlotPrec"] for r in sub), 2) == pytest.approx(float(ref_row[f"{pfx}_SlotPrec"]), abs=0.03)

    # 3-BB macro mechanistic verification: L_bind lifts FG-Top1% & FG-Act% by >2.5x and Full DMMA peaks highest
    for sp in ("test_standard", "test_full"):
        noloss_fg1 = mean(by_key[(bb, sp, "RTR w/o L_bind")]["FG_Top1"] for bb in backbones)
        rtr_fg1 = mean(by_key[(bb, sp, "RTR")]["FG_Top1"] for bb in backbones)
        full_fg1 = mean(by_key[(bb, sp, "Full DMMA")]["FG_Top1"] for bb in backbones)
        full_fga = mean(by_key[(bb, sp, "Full DMMA")]["FG_Act"] for bb in backbones)
        assert rtr_fg1 > 2.5 * noloss_fg1
        assert full_fg1 > rtr_fg1 > 40.0
        assert full_fga > 40.0


@pytest.mark.assets
@pytest.mark.gpu
@pytest.mark.live
def test_live_table3_qvm2_and_flashvtg(tmp_path_factory, test_devices, jobs_per_device):
    out = tmp_path_factory.mktemp("table3_live")
    _run(
        [
            PY, str(SCRIPTS / "run_table3_transfer.py"),
            "--part", "all",
            "--devices", ",".join(test_devices),
            "--jobs-per-device", str(min(jobs_per_device, 3)),
            "--output", str(out),
            "--verify",
        ],
        timeout=5400,
    )
    summary = __import__("json").loads((out / "table3_summary.json").read_text())
    assert summary["qvm2"]["passed"] is True and summary["qvm2"]["checked"] > 0, summary["qvm2"]
    assert summary["flashvtg"]["passed"] is True and summary["flashvtg"]["checked"] >= 6, summary["flashvtg"]

    # Independent check of FlashVTG Table 3(b) output vs v16 paper
    t3b_csv = next((out / "flashvtg").rglob("table3b_flashvtg.csv"))
    got_3b = {r["method"]: r for r in read_csv(t3b_csv)}
    mm = []
    for method, vals in PAPER_TABLE3B.items():
        mm += _compare(got_3b[method], dict(zip(("N_Acc", "G1", "G_AUC"), vals)), ("N_Acc", "G1", "G_AUC"), method)

    # Independent check of QV-M^2 Table 3(a) UniGMR rows vs v16 paper
    res_json = __import__("json").loads(next((out / "qvm2").rglob("table3a_s8.json")).read_text())
    rows3a = {(r["backbone"], r["method"]): r for r in res_json["table3a_rows"]}
    for bb, vals in PAPER_TABLE3A_UNIGMR.items():
        row = next(v for (b, m), v in rows3a.items() if b == bb and m.lower() == "unigmr")
        mm += _compare(row, dict(zip(("mAP", "M.AP", "N_Acc", "G1", "G_AUC"), vals)),
                       ("mAP", "M.AP", "N_Acc", "G1", "G_AUC"), f"qvm2 {bb}")
    assert not mm, "Table 3 mismatches:\n" + "\n".join(mm)


@pytest.mark.assets
@pytest.mark.gpu
@pytest.mark.live
def test_live_fig_s1_generation_smoke(tmp_path_factory, test_devices):
    out = tmp_path_factory.mktemp("figs_live")
    _run(
        [
            PY, str(SCRIPTS / "generate_figures.py"),
            "--figures", "all",
            "--device", test_devices[-1],
            "--output", str(out),
        ],
        timeout=1800,
    )
    for name in (
        "fig1_nacc_map.png", "fig1_nacc_map.pdf",
        "fig3_diagnostics_combined.png", "fig3_diagnostics_combined.pdf",
        "fig_s1_slot_attention.png", "fig_s1_slot_attention.pdf", "fig_s1_slot_attention.json",
    ):
        p = out / name
        assert p.is_file() and p.stat().st_size > 1000, f"Missing/empty figure artifact: {p}"
    attn = __import__("json").loads((out / "fig_s1_slot_attention.json").read_text())
    assert attn["backbone"] == "bam_detr"
    assert len(attn["gt_windows"]) == 2
    assert len(attn["baseline"]["attn"]) == 10 and len(attn["dmma"]["attn"]) == 10


def test_zz_repository_untouched_by_tests(repo_snapshot):
    """Runs last in this module: no stray runs/ outputs or working-tree changes were introduced."""
    before_status, before_runs = repo_snapshot
    after_status, after_runs = _snapshot_repo()
    added_runs = sorted(after_runs - before_runs)
    assert not added_runs, f"Tests wrote into runs/: {added_runs[:20]}"
    assert after_status == before_status, "git status changed during the test session"
