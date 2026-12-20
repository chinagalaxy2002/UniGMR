"""Unified UniGMR command-line interface (`unigmr` / `python -m unigmr.cli`).

Subcommands:
  train      Train Stage-1 (Baseline/+DMMA/ABC/Ablations), Stage-2 Frozen GEQ, Joint FT, or AMR 2-Stage
  eval       Evaluate a single backbone/method across splits with val-only calibration
  fuse       Fit val-only non-negative local-global fusion (C=0.01) & optional 5-fold CV sweep
  table      Reproduce v16 paper tables (table1, table2, table3, supp-diagnostics, supp-benchmarks, all)
  diagnose   Run Stage-1 3-way slot decomposition or DMMA probing attention diagnostics
  latency    Profile single-GPU 3-stage latency & parameters (Table S6)
  visualize  Generate publication figures (Fig. 1, Fig. 3, Fig. S1)
  verify     Verify checkpoints manifest, splits, SHA-256 hashes, and optional parity
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Sequence

import numpy as np
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .io import dump_json, read_jsonl, write_csv
from .modules.fusion import FUSION_C, bounded_fit, fit_nonnegative_fusion, logit_feature
from .paths import (
    BACKBONES,
    CAPACITY_ABLATION_BACKBONES,
    DMMA_MASKS,
    REPO_ROOT,
    TEST_SPLITS,
    ensure_output_dir,
    label_path,
)

SCRIPTS_DIR = REPO_ROOT / "scripts"


def _run_script(script_name: str, extra_args: Sequence[str] = ()) -> int:
    script_path = SCRIPTS_DIR / script_name
    if not script_path.is_file():
        raise FileNotFoundError(f"Reproduction script not found: {script_path}")
    res = subprocess.run([sys.executable, "-u", str(script_path), *extra_args])
    return int(res.returncode)


def _cmd_train(args: argparse.Namespace) -> int:
    method = args.method
    bb = args.backbone
    smoke_steps = int(args.smoke_steps) if args.smoke_steps else (2 if args.smoke else 0)

    if method in ("baseline-geq", "dmma-geq"):
        from .training.stage2_geq import train_stage2_geq

        res = train_stage2_geq(
            backbone=bb,
            variant="baseline" if method == "baseline-geq" else "dmma",
            stage1_checkpoint=args.stage1_checkpoint,
            output=args.output,
            device=args.device,
            max_epochs=args.max_epochs,
            patience=args.patience if args.patience is not None else 20,
            resume=args.resume,
            smoke=bool(args.smoke and not args.smoke_steps),
            smoke_steps=int(args.smoke_steps or 0),
        )
        print(json.dumps(res, indent=2))
        return 0

    if method in ("mlp_adapter", "rtr_noloss", "dmma_noloss", "baseline_native_lbind"):
        from .training.ablations import train_capacity_lbind

        res = train_capacity_lbind(
            backbone=bb,
            variant=method,
            output=args.output,
            device=args.device,
            max_epochs=args.max_epochs or 200,
            patience=args.patience or 50,
            lr=args.lr,
            smoke_steps=smoke_steps,
            resume=args.resume,
        )
        print(json.dumps(res, indent=2))
        return 0

    if method == "sa_qd":
        from .training.ablations import train_sa_qd

        res = train_sa_qd(
            backbone=bb,
            output=args.output,
            device=args.device,
            batch_size=args.batch_size,
            lr=args.lr,
            max_epochs=args.max_epochs,
            patience=args.patience,
            smoke_steps=smoke_steps,
            resume=args.resume,
        )
        print(json.dumps(res, indent=2))
        return 0

    if method.startswith("amr-"):
        from .training.amr_stage2 import (
            train_amr_abc,
            train_amr_distill,
            train_amr_geq,
            train_amr_joint_ft,
            train_amr_pretrain,
            train_amr_sa_qd,
        )

        if bb != "amr":
            raise ValueError(f"Method {method!r} requires --backbone amr (got {bb!r})")
        if method == "amr-pretrain":
            res = train_amr_pretrain(
                regime=args.amr_regime,
                mask=args.mask,
                output=args.output,
                device=args.device,
                workers=args.workers if args.workers is not None else 2,
                max_epochs=args.max_epochs or 200,
                patience=args.patience or 50,
                resume=args.resume,
                smoke_steps=smoke_steps,
            )
        elif method == "amr-distill":
            res = train_amr_distill(
                regime=args.amr_regime,
                stage1_checkpoint=args.stage1_checkpoint,
                output=args.output,
                device=args.device,
                mask=args.mask,
                workers=args.workers if args.workers is not None else 2,
                max_epochs=args.max_epochs or 100,
                patience=args.patience or 30,
                resume=args.resume,
                smoke_steps=smoke_steps,
            )
        elif method in ("amr-geq", "amr-base-geq"):
            res = train_amr_geq(
                variant="baseline" if method == "amr-base-geq" else "dmma",
                stage2_checkpoint=args.stage1_checkpoint,
                output=args.output,
                device=args.device,
                max_epochs=args.max_epochs or 200,
                patience=args.patience or 20,
                resume=args.resume,
                smoke=bool(args.smoke and not args.smoke_steps),
                smoke_steps=int(args.smoke_steps or 0),
            )
        elif method == "amr-joint-ft":
            res = train_amr_joint_ft(
                stage2_dmma_ckpt=args.stage1_checkpoint,
                output=args.output,
                device=args.device,
                max_epochs=args.max_epochs or 200,
                patience=args.patience or 20,
                workers=args.workers if args.workers is not None else 0,
                resume=args.resume,
                smoke_steps=smoke_steps,
            )
        elif method == "amr-abc":
            if not args.mask:
                raise ValueError("--mask (e.g., BC, A, AC, AB) is required for amr-abc")
            res = train_amr_abc(
                mask=args.mask,
                output_root=args.output,
                device=args.device,
                workers=args.workers if args.workers is not None else 2,
                resume=args.resume,
                smoke_steps=smoke_steps,
            )
        elif method == "amr-sa-qd":
            res = train_amr_sa_qd(
                output_root=args.output,
                device=args.device,
                workers=args.workers if args.workers is not None else 2,
                resume=args.resume,
                smoke_steps=smoke_steps,
            )
        else:
            raise ValueError(f"Unknown AMR method: {method!r}")
        print(json.dumps(res, indent=2))
        return 0

    if method.startswith("abc-"):
        from .training.ablations import train_dmma_abc

        res = train_dmma_abc(
            backbone=bb,
            mask=method[4:],
            output=args.output,
            device=args.device,
            max_epochs=args.max_epochs,
            patience=args.patience,
            workers=args.workers if args.workers is not None else 0,
            resume=args.resume,
            smoke_steps=smoke_steps,
        )
        print(json.dumps(res, indent=2))
        return 0

    from .training.stage1 import train_stage1

    res = train_stage1(
        backbone=bb,
        method=method,
        output=args.output,
        device=args.device,
        stage1_checkpoint=args.stage1_checkpoint,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        workers=args.workers,
        resume=args.resume,
        smoke_steps=smoke_steps,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from .evaluation.inference import infer_backbone

    res = infer_backbone(
        backbone=args.backbone,
        method=args.method,
        splits=args.splits,
        device=args.device,
        output_dir=args.output,
        stage1_checkpoint=args.stage1_checkpoint,
        geq_checkpoint=args.geq_checkpoint,
        fusion_path=args.fusion_config,
        limit=args.limit,
        legacy_grid=args.legacy_grid,
        verify_hash=not args.no_verify_hash,
        pair_export_mode=False,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_fuse(args: argparse.Namespace) -> int:
    from .evaluation.operating_points import aligned_predictions

    truth_val = read_jsonl(args.val_labels if args.val_labels is not None else label_path("val"))
    local_rows = read_jsonl(args.local_val)
    geq_rows = read_jsonl(args.geq_val)
    _, p_local, y_val = aligned_predictions(local_rows, truth_val)
    _, p_geq, _ = aligned_predictions(geq_rows, truth_val)

    fitted = fit_nonnegative_fusion(p_local, p_geq, y_val, c=args.c)
    out_dir = ensure_output_dir(args.output, "fusion")
    dump_json(out_dir / "fusion_val.json", fitted)
    print(json.dumps(fitted, indent=2))

    if args.cv_sweep:
        x_val = np.column_stack((logit_feature(p_local).ravel(), logit_feature(p_geq).ravel()))
        groups = np.array([row["vid"] for row in truth_val])
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        cv_rows = []
        for c_val in (1e-4, 1e-3, 1e-2, 0.1, 1.0, 1e6):
            oof = np.zeros(len(y_val), dtype=float)
            for tr, va in sgkf.split(x_val, y_val, groups):
                w = bounded_fit(x_val[tr], y_val[tr], c=c_val)
                oof[va] = expit(w[0] * x_val[va, 0] + w[1] * x_val[va, 1] + w[2])
            pos_s, neg_s = oof[y_val], oof[~y_val]
            t85, t90 = np.quantile(pos_s, 0.15), np.quantile(pos_s, 0.10)
            cv_rows.append(
                {
                    "C": c_val,
                    "cv_log_loss": round(float(log_loss(y_val, np.clip(oof, 1e-6, 1.0 - 1e-6))), 4),
                    "cv_auroc": round(100.0 * float(roc_auc_score(y_val, oof)), 2),
                    "cv_r85_90_tnr": round(
                        50.0 * (float((neg_s < t85).mean()) + float((neg_s < t90).mean())), 2
                    ),
                }
            )
        write_csv(out_dir / "cv_sweep.csv", cv_rows)
        print(json.dumps(cv_rows, indent=2))
    return 0


def _cmd_table(args: argparse.Namespace) -> int:
    mapping = {
        "table1": [("table1", "run_table1_main.py")],
        "table2": [("table2", "run_table2_ablations.py")],
        "table3": [("table3", "run_table3_transfer.py")],
        "supp-diagnostics": [("supp_diagnostics", "run_supp_diagnostics.py")],
        "supp-benchmarks": [("supp_benchmarks", "run_supp_benchmarks.py")],
        "all": [
            ("table1", "run_table1_main.py"),
            ("table2", "run_table2_ablations.py"),
            ("table3", "run_table3_transfer.py"),
            ("supp_diagnostics", "run_supp_diagnostics.py"),
            ("supp_benchmarks", "run_supp_benchmarks.py"),
        ],
    }
    common: list[str] = []
    if args.devices:
        from .evaluation.inference import normalize_devices

        common.extend(["--devices", *normalize_devices(args.devices)])
    if args.jobs_per_device is not None:
        common.extend(["--jobs-per-device", str(args.jobs_per_device)])
    if args.skip_existing:
        common.append("--skip-existing")
    if args.verify:
        common.append("--verify")

    main_preds_arg = args.main_preds
    if args.target == "all" and args.output is not None and main_preds_arg is None:
        main_preds_arg = Path(args.output) / "table1"

    for subdir, script_name in mapping[args.target]:
        extra = list(common)
        if args.output is not None:
            target_out = (Path(args.output) / subdir) if args.target == "all" else Path(args.output)
            extra.extend(["--output", str(target_out)])
        if args.part is not None and script_name in (
            "run_table2_ablations.py",
            "run_table3_transfer.py",
            "run_supp_diagnostics.py",
            "run_supp_benchmarks.py",
        ):
            extra.extend(["--part", str(args.part)])
        if main_preds_arg is not None and script_name in (
            "run_table2_ablations.py",
            "run_supp_diagnostics.py",
            "run_supp_benchmarks.py",
        ):
            extra.extend(["--main-preds", str(main_preds_arg)])
        rc = _run_script(script_name, extra)
        if rc != 0:
            return rc
    return 0


def _cmd_diagnose(args: argparse.Namespace) -> int:
    if args.mode == "probing":
        from .evaluation.diagnostics import run_probing_suite

        res = run_probing_suite(
            backbones=args.backbones,
            output_dir=args.output,
            device=args.device,
            devices=args.devices,
            jobs_per_device=args.jobs_per_device,
            splits=args.splits,
        )
        print(json.dumps(res["macro"], indent=2))
        return 0

    if args.native_preds is None:
        raise ValueError("--native-preds is required when --mode slots")
    from .evaluation.diagnostics import apply_temporal_nms, compute_3way_and_oracle

    preds = read_jsonl(args.native_preds)
    labels = read_jsonl(label_path(args.split))
    if args.nms_iou is not None:
        preds = apply_temporal_nms(preds, iou_thresh=args.nms_iou)
    res = compute_3way_and_oracle(preds, labels)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_latency(args: argparse.Namespace) -> int:
    from .evaluation.latency import profile_latency_table

    res = profile_latency_table(
        backbones=args.backbones,
        device=args.device,
        output_dir=args.output,
        n_queries=args.queries,
        warmup=args.warmup,
    )
    print(json.dumps(res["summary"], indent=2))
    return 0


def _cmd_visualize(args: argparse.Namespace) -> int:
    extra = ["--figures", args.figures, "--device", args.device]
    if args.results_dir is not None:
        extra.extend(["--results-dir", str(args.results_dir)])
    if args.output is not None:
        extra.extend(["--output", str(args.output)])
    if args.qid is not None:
        extra.extend(["--qid", str(args.qid)])
    return _run_script("generate_figures.py", extra)


def _cmd_verify(args: argparse.Namespace) -> int:
    extra: list[str] = []
    if args.sha256:
        extra.append("--sha256")
    if args.quick_parity:
        extra.append("--quick-parity")
    if args.device is not None:
        extra.extend(["--device", str(args.device)])
    if args.manifest is not None:
        extra.extend(["--manifest", str(args.manifest)])
    return _run_script("verify_checkpoints.py", extra)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="unigmr",
        description="UniGMR: Unified Multi-Moment Modeling and Existence Decoupling for GMR.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. train
    train_methods = (
        "baseline",
        "dmma",
        "baseline-geq",
        "dmma-geq",
        "joint-ft",
        *(f"abc-{m}" for m in DMMA_MASKS),
        "mlp_adapter",
        "rtr_noloss",
        "dmma_noloss",
        "baseline_native_lbind",
        "sa_qd",
        "amr-pretrain",
        "amr-distill",
        "amr-geq",
        "amr-base-geq",
        "amr-joint-ft",
        "amr-abc",
        "amr-sa-qd",
    )
    p_tr = sub.add_parser("train", help="Train Stage-1, Stage-2 Frozen GEQ, Ablations, or AMR 2-Stage")
    p_tr.add_argument("--backbone", choices=BACKBONES, required=True)
    p_tr.add_argument("--method", choices=train_methods, required=True)
    p_tr.add_argument("--device", default="cuda:0")
    p_tr.add_argument("--output", type=Path, default=None)
    p_tr.add_argument("--stage1-checkpoint", type=Path, default=None)
    p_tr.add_argument("--max-epochs", type=int, default=None)
    p_tr.add_argument("--patience", type=int, default=None)
    p_tr.add_argument("--batch-size", type=int, default=None)
    p_tr.add_argument("--lr", type=float, default=None)
    p_tr.add_argument("--workers", type=int, default=None)
    p_tr.add_argument("--amr-regime", choices=("baseline", "dmma"), default="dmma")
    p_tr.add_argument("--mask", default=None, help="DMMA mask for amr-abc / amr-pretrain / amr-distill")
    p_tr.add_argument("--resume", action="store_true")
    p_tr.add_argument(
        "--smoke",
        action="store_true",
        help="Fast smoke run (1-batch freeze check for Stage-2 GEQ; 2-batch epoch for Stage-1/ablations/AMR)",
    )
    p_tr.add_argument(
        "--smoke-steps",
        type=int,
        default=0,
        help="Optional cap on training batches per smoke epoch across trainers (0 = full training)",
    )
    p_tr.set_defaults(func=_cmd_train)

    # 2. eval
    eval_methods = (
        "baseline",
        "dmma",
        "baseline-geq",
        "dmma-geq",
        "unigmr",
        "joint-ft",
        *(f"abc-{m}" for m in DMMA_MASKS),
        "mlp_adapter",
        "rtr_noloss",
        "dmma_noloss",
        "baseline_native_lbind",
        "sa_qd",
    )
    p_ev = sub.add_parser("eval", help="Evaluate one backbone and method across splits")
    p_ev.add_argument("--backbone", choices=BACKBONES, required=True)
    p_ev.add_argument("--method", choices=eval_methods, required=True)
    p_ev.add_argument("--splits", nargs="+", choices=("val", *TEST_SPLITS), default=["test_standard", "test_full"])
    p_ev.add_argument("--device", default="cuda:0")
    p_ev.add_argument("--output", type=Path, default=None)
    p_ev.add_argument("--stage1-checkpoint", type=Path, default=None)
    p_ev.add_argument("--geq-checkpoint", type=Path, default=None)
    p_ev.add_argument("--fusion-config", type=Path, default=None)
    p_ev.add_argument("--limit", type=int, default=None)
    p_ev.add_argument("--legacy-grid", action="store_true")
    p_ev.add_argument("--no-verify-hash", action="store_true")
    p_ev.set_defaults(func=_cmd_eval)

    # 3. fuse
    p_fu = sub.add_parser("fuse", help="Fit val-only non-negative local-global fusion (C=0.01)")
    p_fu.add_argument("--local-val", type=Path, required=True, help="Validation local predictions JSONL")
    p_fu.add_argument("--geq-val", type=Path, required=True, help="Validation GEQ predictions JSONL")
    p_fu.add_argument("--val-labels", type=Path, default=None)
    p_fu.add_argument("--c", type=float, default=FUSION_C)
    p_fu.add_argument("--cv-sweep", action="store_true", help="Run 5-fold video-grouped CV sweep over C")
    p_fu.add_argument("--output", type=Path, default=None)
    p_fu.set_defaults(func=_cmd_fuse)

    # 4. table
    p_tb = sub.add_parser("table", help="Reproduce v16 paper tables")
    p_tb.add_argument(
        "target",
        choices=("table1", "table2", "table3", "supp-diagnostics", "supp-benchmarks", "all"),
    )
    p_tb.add_argument("--devices", nargs="+", default=None, help="CUDA devices (space- or comma-separated)")
    p_tb.add_argument(
        "--jobs-per-device",
        type=int,
        default=None,
        help="Concurrent subprocesses per GPU (table runners default to 4)",
    )
    p_tb.add_argument("--part", default=None, help="Optional table sub-part (e.g. 2a, 2b, qvm2, flashvtg, s3a, s3b, s4, s5, s6, s7)")
    p_tb.add_argument("--main-preds", type=Path, default=None, help="Optional Table 1 output directory to reuse cached predictions")
    p_tb.add_argument("--output", type=Path, default=None)
    p_tb.add_argument("--skip-existing", action="store_true")
    p_tb.add_argument("--verify", action="store_true")
    p_tb.set_defaults(func=_cmd_table)

    # 5. diagnose
    p_dg = sub.add_parser("diagnose", help="Run Stage-1 3-way slot decomposition or DMMA probing diagnostics")
    p_dg.add_argument("--mode", choices=("probing", "slots"), default="probing")
    p_dg.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(CAPACITY_ABLATION_BACKBONES))
    p_dg.add_argument("--splits", nargs="+", default=["test_standard", "test_full"])
    p_dg.add_argument("--native-preds", type=Path, default=None, help="Native predictions JSONL for --mode slots")
    p_dg.add_argument("--split", default="test_full", help="Label split for --mode slots")
    p_dg.add_argument("--nms-iou", type=float, default=None, help="Optional temporal NMS IoU threshold")
    p_dg.add_argument("--device", default="cuda:0")
    p_dg.add_argument("--devices", nargs="+", default=None, help="Optional multi-GPU list for --mode probing")
    p_dg.add_argument("--jobs-per-device", type=int, default=4, help="Concurrent subprocesses per GPU (default: 4)")
    p_dg.add_argument("--output", type=Path, default=None)
    p_dg.set_defaults(func=_cmd_diagnose)

    # 6. latency
    p_lt = sub.add_parser("latency", help="Profile single-GPU 3-stage latency & parameters (Table S6)")
    p_lt.add_argument("--backbones", nargs="+", choices=BACKBONES, default=["moment_detr", "cg_detr", "sim_detr", "bam_detr"])
    p_lt.add_argument("--device", default="cuda:0")
    p_lt.add_argument("--queries", type=int, default=120)
    p_lt.add_argument("--warmup", type=int, default=20)
    p_lt.add_argument("--output", type=Path, default=None)
    p_lt.set_defaults(func=_cmd_latency)

    # 7. visualize
    p_vz = sub.add_parser("visualize", help="Generate Fig. 1, Fig. 3, and Fig. S1")
    p_vz.add_argument("--figures", choices=("all", "fig1", "fig3", "figs1"), default="all")
    p_vz.add_argument("--results-dir", type=Path, default=None)
    p_vz.add_argument("--output", type=Path, default=None)
    p_vz.add_argument("--device", default="cuda:0")
    p_vz.add_argument("--qid", default=None)
    p_vz.set_defaults(func=_cmd_visualize)

    # 8. verify
    p_vf = sub.add_parser("verify", help="Verify checkpoints manifest, splits, and optional parity")
    p_vf.add_argument("--sha256", action="store_true")
    p_vf.add_argument("--quick-parity", action="store_true")
    p_vf.add_argument("--device", default="cpu", help="Device for --quick-parity loading checks")
    p_vf.add_argument("--manifest", type=Path, default=None)
    p_vf.set_defaults(func=_cmd_verify)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
