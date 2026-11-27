"""Run a published DETR configuration from its packaged checkpoint and features."""

import argparse
from functools import partial
from pathlib import Path

from common import (
    BACKBONES, EXPERIMENTS, MASKS, METHODS, ROOT, TESTS, asset, configure_data,
    model_config, output_dir, read, setup_sources, sha, table_entry, trained_model_config,
)


def load_model(entry, config, device, method=None):
    import torch
    from soccergmr.backbones.registry import build, get_spec
    from soccergmr.geq import GEQFull

    base, _ = build(config, device)
    saved = torch.load(asset(entry["base"]), map_location="cpu", weights_only=False)
    if method == "joint-ft":
        wrapped = GEQFull(base, get_spec(entry["backbone"])).to(device)
        wrapped.load_state_dict(saved["model"], strict=True)
        return wrapped.eval()
    base.load_state_dict(saved["model"], strict=True)
    if entry["head"]:
        wrapped = GEQFull(base, get_spec(entry["backbone"])).to(device)
        head = torch.load(asset(entry["head"]), map_location="cpu", weights_only=False)
        base_key = "baseline_sha256" if config["_method"] == "baseline" else "dmma_sha256"
        if head[base_key] != sha(asset(entry["base"])):
            raise ValueError("GEQ checkpoint requires a different localization checkpoint")
        wrapped.geq.load_state_dict(head["geq"], strict=True)
        base = wrapped
    return base.eval()


def evaluate_batches(model, config, split, method, limit, device, legacy_grid=False, fit_fusion=False):
    import torch
    from torch.utils.data import DataLoader, Subset
    from metrics import logit_feature
    from scipy.special import expit
    from soccergmr.backbones.registry import forward, get_spec
    from soccergmr.data import SoccerDataset, collate, move
    from soccergmr.predict import export
    from localization import native_export

    backbone = config["backbone"]
    data = SoccerDataset(config, split, get_spec(backbone))
    count = len(data) if limit is None else min(limit, len(data))
    loader = DataLoader(Subset(data, range(count)), batch_size=config["protocol"]["eval_batch_size"], collate_fn=collate)
    exporter = export
    if legacy_grid and config["_method"] == "baseline" and backbone not in ("bm_detr", "bam_detr", "uvcom"):
        from soccergmr.predict import export_baseline
        exporter = partial(export_baseline, backbone=backbone, clip_length=config["data"]["clip_seconds"],
                           threshold=config["architecture"].get("exist_gate_thd", 0.4))
    predictions, native = [], []
    with torch.inference_mode():
        for metas, inputs, _ in loader:
            outputs = forward(model, backbone, move(inputs, device), metas=metas)
            localization = outputs.get("native_output", outputs)
            rows = exporter(localization, metas)
            continuous = native_export(localization, metas)
            if method in ("baseline-geq", "dmma-geq", "unigmr", "joint-ft"):
                scores = outputs["geq_logit"].reshape(-1).sigmoid().cpu().numpy()
                if method == "unigmr" and not fit_fusion:
                    fusion = read(ROOT / f"fusion/{backbone}.json")
                    dmma = logit_feature([row["pred_exist_score"] for row in rows]).ravel()
                    scores = expit(fusion["w_dmma"] * dmma + fusion["w_geq"] * logit_feature(scores).ravel() + fusion["intercept"])
                score_key = "pred_exist_score_geq" if fit_fusion else "pred_exist_score"
                for row, score in zip(rows, scores, strict=True):
                    row[score_key] = float(score)
            elif method.startswith("abc-"):
                for row, continuous_row in zip(rows, continuous, strict=True):
                    row["pred_exist_score"] = max(window[2] for window in continuous_row["pred_relevant_windows"])
            predictions.extend(rows)
            native.extend(continuous)
    return predictions, native, data.data[:count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--method", choices=(*METHODS, *(f"abc-{x}" for x in MASKS)),
                        required=True)
    parser.add_argument("--split", nargs="+", choices=("val", *TESTS), default=["test_standard", "test_full"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, help="Small inference smoke test, without reporting metrics")
    parser.add_argument("--legacy-grid", action="store_true", help="Use the historical 2-second grid for the first five baselines")
    parser.add_argument("--stage1-checkpoint", type=Path, help="Evaluate a locally trained Stage-1 best.pt")
    parser.add_argument("--geq-checkpoint", type=Path, help="Evaluate the corresponding locally trained GEQ head")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    method = args.method
    entry = table_entry(method.removeprefix("abc-"), args.backbone)
    custom = args.stage1_checkpoint is not None
    fits_custom_fusion = (custom and method == "unigmr") or (method == "joint-ft")
    needs_head = method in ("baseline-geq", "dmma-geq", "unigmr")
    if args.geq_checkpoint and (not custom or not needs_head):
        parser.error("--geq-checkpoint requires a matching --stage1-checkpoint and a GEQ method")
    if custom and needs_head and not args.geq_checkpoint:
        parser.error("A custom GEQ method requires --geq-checkpoint")
    if custom and not args.output:
        parser.error("Custom checkpoints require a dedicated --output directory")
    if fits_custom_fusion and args.limit is not None:
        parser.error("Custom fusion requires the full validation split")
    setup_sources(None if method in ("baseline-geq", "joint-ft") else entry["base"])
    import numpy as np
    import torch
    if not hasattr(np, "trapezoid"):
        np.trapezoid = np.trapz
    from soccergmr.checkpoint import seed_all
    from soccergmr.io import dump_json, dump_jsonl
    from soccergmr.evaluation import evaluate
    from soccergmr.evaluation.official.metrics import compute_mAP
    from metrics import aligned_predictions, fit, localization_scores, score
    from localization import multitarget_scores

    torch.set_num_threads(2)
    config = model_config(entry, "val")
    if custom:
        config = trained_model_config(args.stage1_checkpoint, args.backbone, method)
        if method.startswith("abc-") and config["architecture"].get("abc_active_modules") != method.removeprefix("abc-"):
            raise ValueError("The checkpoint's training mask differs from the requested ablation")
        entry = dict(entry, base=str(args.stage1_checkpoint.resolve()),
                     head=str(args.geq_checkpoint.resolve()) if args.geq_checkpoint else "")
    weights = {entry[key]: sha(asset(entry[key])) for key in ("base", "head") if entry[key]}
    if method.startswith("abc-") and not config["architecture"].get("abc_active_modules"):
        config["architecture"]["abc_active_modules"] = method.removeprefix("abc-")
    seed_all(config["protocol"]["seed"])
    model = load_model(entry, config, args.device, method=method)
    run_name = method
    if args.legacy_grid:
        run_name += "-legacy-grid"
    if args.limit is not None:
        run_name += f"-smoke-{args.limit}"
    output = output_dir(args.output, "inference") / args.backbone / run_name
    splits = args.split if args.limit else list(dict.fromkeys(["val", *args.split]))
    points = None
    outputs = {}
    fusion_weights = None
    if fits_custom_fusion:
        import sys
        from scipy.special import expit
        from metrics import logit_feature

        sys.path.insert(0, str(EXPERIMENTS / "uvcom_unigmr_audit_20261119"))
        from fusion_nonnegative import C, bounded_fit

    for split in splits:
        configure_data(config, split)
        rows, native, truth = evaluate_batches(model, config, split, method, args.limit, args.device,
                                               args.legacy_grid, fits_custom_fusion)
        if fits_custom_fusion:
            aligned, local, target = aligned_predictions(rows, truth)
            geq = [row["pred_exist_score_geq"] for row in aligned]
            logits = np.column_stack((logit_feature(local), logit_feature(geq)))
            if split == "val":
                fusion_weights = bounded_fit(logits, target)
                dump_json(output / "fusion.json", {
                    "C": C, "w_dmma": float(fusion_weights[0]), "w_geq": float(fusion_weights[1]),
                    "intercept": float(fusion_weights[2]), "validation_labels_sha256": sha(Path(config["data"]["splits"]["val"])),
                    "weights": weights,
                })
            scores = expit(logits @ fusion_weights[:2] + fusion_weights[2])
            for row, score_value in zip(aligned, scores, strict=True):
                row["pred_exist_score_local"] = row["pred_exist_score"]
                row["pred_exist_score"] = float(score_value)
        dest = output / split
        dump_jsonl(dest / "predictions.jsonl", rows)
        dump_jsonl(dest / "native_localization.jsonl", native)
        if args.limit is None:
            aligned, p, y = aligned_predictions(rows, truth)
            if split == "val":
                points = fit(p, y)
                dump_json(output / "validation_fit.json", points.record())
            else:
                record = evaluate(rows, truth)
                record["operating_points"] = score(points, p, y, localization_scores(aligned, truth))
                if method == "unigmr" and not custom:
                    record["operating_points"]["paper_cal_gmiou1_auc"] = record["operating_points"]["cal_gmiou1_auc"]
                record["multitarget"] = multitarget_scores(native, truth)
                record["native_ungated_mAP"] = compute_mAP(native, truth, num_workers=1)["mAP"]
                dump_json(dest / "metrics.json", record)
                outputs[split] = {"queries": len(rows), **record["brief"]}
        print(f"{args.backbone}/{method}/{split}: {len(rows)} predictions", flush=True)
    dump_json(output / "run.json", {"device": args.device, "limit": args.limit, "metrics": outputs,
                                    "weights": weights})


if __name__ == "__main__":
    main()
