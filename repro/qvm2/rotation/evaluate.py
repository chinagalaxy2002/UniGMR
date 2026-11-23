"""Evaluate frozen QV-M²-GMR models on the original ID test and 20 rotations."""

import argparse
import copy
import csv
import json
from pathlib import Path
import statistics
import sys

import numpy as np

QV_REPRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(QV_REPRO))

import evaluate_and_summarize as scoring
import run_stage1 as stage1
from backbone_groups import BACKBONE_GROUPS, METHODS
from run_stage2_geq import FrozenGEQ
from soccergmr.io import dump_json, dump_jsonl, read_jsonl, sha256

from prepare import COMPOSITIONS, ROTATIONS_PER_COMPOSITION


def require_checkpoint(directory, label):
    metadata = json.loads((directory / "complete.json").read_text())
    checkpoint = directory / "best.pt"
    if metadata["status"] != "complete" or metadata["best_sha256"] != sha256(checkpoint):
        raise ValueError(f"{label} does not match completed checkpoint: {checkpoint}")
    return checkpoint, metadata


def checked_rotations(rotation_root, union):
    manifest = json.loads((rotation_root / "manifest.json").read_text())
    index = {row["qid"]: row for row in union}
    if len(index) != len(union) or len(index) != manifest["unique"]:
        raise ValueError("Union JSONL contains duplicate or missing qids")
    for spec in manifest["sets"]:
        path = rotation_root / spec["file"]
        rows = read_jsonl(path)
        if sha256(path) != spec["sha256"] or any(index.get(row["qid"]) != row for row in rows):
            raise ValueError(f"Rotation data does not match manifest or union: {path}")
        yield spec, rows


def clip_interval(labels, values):
    """Paired, class-stratified clip bootstrap, conditional on frozen checkpoints."""
    rng = np.random.default_rng(20261123)
    estimates = np.zeros((2000, values.shape[1]))
    for present in (True, False):
        indices = [i for i, row in enumerate(labels) if bool(row["relevant_windows"]) == present]
        _, group = np.unique([labels[i]["vid"] for i in indices], return_inverse=True)
        counts = np.bincount(group)
        totals = np.zeros((len(counts), values.shape[1]))
        np.add.at(totals, group, values[indices])
        draws = rng.integers(len(counts), size=(len(estimates), len(counts)))
        estimates += len(indices) / len(labels) * totals[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    return np.percentile(estimates, [2.5, 97.5], axis=0).T.tolist()


def paired_diagnostics(labels, local_gate, fusion_gate, truth, differences):
    intervals = clip_interval(labels, differences)
    report = dict(H_95=intervals[0], D_95=intervals[1])
    for name, mask in (("positive", truth), ("negative", ~truth)):
        report[name] = {
            "opened": int((mask & ~local_gate & fusion_gate).sum()),
            "closed": int((mask & local_gate & ~fusion_gate).sum()),
            "contribution_pp": float(differences[mask, 1].sum() / len(truth)),
        }
    return report


def fuse(features, weights):
    return scoring.expit(features @ weights[:2] + weights[2])


def gate_metrics(backbone, method, split, labels, diagnostics, local, geq, weights, points):
    aligned, local_prob, truth = scoring.aligned_predictions(local, labels)
    _, geq_prob, _ = scoring.aligned_predictions(geq, labels)
    location = scoring.localization_scores(aligned, labels)
    closed, opened, _ = location
    features = np.column_stack((scoring.logit_feature(local_prob), scoring.logit_feature(geq_prob)))
    probabilities = (local_prob, geq_prob, fuse(features, weights))

    row = dict(backbone=backbone, method=method, split=split)
    gates = []
    for tag, prob, wp in zip(("local", "geq", "fusion"), probabilities, points):
        gates.append(prob >= wp.recall[85]["threshold"])
        metrics = scoring.score(wp, prob, truth, location)
        for key in ("r85_gmiou1", "r85_tpr", "r85_tnr", "raw_ece", "cal_gmiou1_auc"):
            row[f"{tag}_{key}"] = metrics[key]
        row[f"{tag}_AUROC"] = 100 * scoring.roc_auc_score(truth, prob)
    before = np.where(gates[0], opened, closed)
    after = np.where(gates[2], opened, closed)
    oracle = np.where(truth, opened, closed)
    differences = 100 * np.column_stack((oracle - before, after - before))
    row["oracle"] = 100 * oracle.mean()
    row["H"], row["D"] = differences.mean(axis=0)
    row["delta_AUROC"] = row["fusion_AUROC"] - row["local_AUROC"]
    if split == "fixed":
        dump_json(diagnostics, paired_diagnostics(labels, gates[0], gates[2], truth, differences))
    return row


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run(work_root, rotation_root, output, backbone, device, stage1_only):
    val = read_jsonl(work_root / "data/annotations/val.jsonl")
    fixed = read_jsonl(work_root / "data/annotations/test.jsonl")
    union = read_jsonl(rotation_root / "union.jsonl")
    rotations = list(checked_rotations(rotation_root, union))
    expected = [count for count in COMPOSITIONS for _ in range(ROTATIONS_PER_COMPOSITION)]
    if [item["id"] for item, _ in rotations] != expected:
        raise ValueError("Expected 20 manifest entries in the published ID/OOD composition order")

    output.mkdir(parents=True, exist_ok=True)
    paired = {}
    geq_metrics = []
    input_hashes = {}
    for method in METHODS:
        stage1_dir = work_root / "runs/stage1" / backbone / method
        checkpoint, metadata = require_checkpoint(stage1_dir, "Stage 1")
        input_hashes[method] = {"stage1": metadata["best_sha256"]}
        saved = stage1.ck.load(checkpoint, stage="gmr")
        config = copy.deepcopy(saved["config"])
        config["data"]["splits"]["test_standard"] = str(rotation_root / "union.jsonl")
        config["data"]["features"]["standard"] = str(rotation_root / "features")
        spec = stage1.get_spec(backbone)
        dataset = stage1.QVM2GMRDataset(config, "test_standard", spec)
        base, criterion = stage1.build_qvm2_backbone(config, device)
        del criterion
        base.load_state_dict(saved["model"], strict=True)
        local_rows = stage1.predict_continuous(base, dataset, config, device)
        scoring.aligned_predictions(local_rows, union)
        dump_jsonl(output / f"{method}_predictions.jsonl", local_rows)
        local_by_id = {row["qid"]: row for row in local_rows}
        paired[method] = [
            stage1.evaluate_qvm2_gmr([local_by_id[row["qid"]] for row in rows], rows)["brief"]
            for _, rows in rotations
        ]
        if stage1_only:
            continue

        stage2_dir = work_root / "runs/stage2" / backbone / method
        geq_checkpoint, complete = require_checkpoint(stage2_dir, "Stage 2")
        metadata_hash = metadata["best_sha256"]
        head = stage1.ck.load(geq_checkpoint, stage=f"frozen_{method}_geq")
        if not complete["exact_localization_parity"] or complete["s1_best_sha256"] != metadata_hash or head["s1_best_sha256"] != metadata_hash:
            raise ValueError("GEQ head requires the exact frozen Stage-1 checkpoint")
        input_hashes[method]["stage2"] = complete["best_sha256"]
        model = FrozenGEQ(base, spec).to(device)
        model.geq.load_state_dict(head["geq"], strict=True)
        raw_geq = stage1.predict_continuous(model, dataset, config, device)
        aligned, _, _ = scoring.aligned_predictions(raw_geq, union)
        geq_rows = [
            {**local_by_id[row["qid"]], "pred_exist_score": row["pred_exist_score"]}
            for row in aligned
        ]
        dump_jsonl(output / f"{method}_geq_predictions.jsonl", geq_rows)
        geq_by_id = {row["qid"]: row for row in geq_rows}
        _, val_local, val_geq, val_features, val_truth = scoring.load_pair(
            work_root, val, backbone, method, "best_val_predictions.jsonl"
        )
        weights = scoring.bounded_fit(val_features, val_truth)
        points = tuple(scoring.fit(prob, val_truth) for prob in (val_local, val_geq, fuse(val_features, weights)))
        dump_json(output / f"{method}_validation_parameters.json", {
            "weights": weights.tolist(),
            "working_points": dict(zip(("local", "geq", "fusion"), (point.record() for point in points))),
        })
        fixed_local = read_jsonl(stage1_dir / "test_predictions.jsonl")
        fixed_geq = read_jsonl(stage2_dir / "test_predictions.jsonl")
        scoring.load_pair(work_root, fixed, backbone, method, "test_predictions.jsonl")
        diagnostics = output / f"{method}_fixed_diagnostics.json"
        geq_metrics.append(gate_metrics(backbone, method, "fixed", fixed, diagnostics, fixed_local, fixed_geq, weights, points))
        for info, labels in rotations:
            local = [local_by_id[row["qid"]] for row in labels]
            geq = [geq_by_id[row["qid"]] for row in labels]
            name = Path(info["file"]).stem
            geq_metrics.append(gate_metrics(backbone, method, name, labels, diagnostics, local, geq, weights, points))
        del model, base

    pair_rows = []
    for i, (item, _) in enumerate(rotations):
        baseline, dmma = (paired[method][i] for method in METHODS)
        for metric, value in baseline.items():
            if isinstance(value, (int, float)) and not metric.startswith("n_"):
                other = dmma[metric]
                pair_rows.append(dict(file=item["file"], id=item["id"], ood=item["ood"],
                                      metric=metric, baseline=value, dmma=other, delta=round(other - value, 5)))
    write_csv(output / "paired.csv", pair_rows)
    summary = []
    for metric in ("mR+@3", "Multi.AP", "AUROC"):
        for count in COMPOSITIONS if metric == "AUROC" else (COMPOSITIONS[0],):
            rows = [row for row in pair_rows if row["metric"] == metric and row["id"] == count]
            deltas = [row["delta"] for row in rows]
            summary.append(dict(backbone=backbone, metric=metric,
                                id=count if metric == "AUROC" else "positive only",
                                baseline=statistics.mean(row["baseline"] for row in rows),
                                dmma=statistics.mean(row["dmma"] for row in rows),
                                delta_mean=statistics.mean(deltas),
                                delta_min=min(deltas), delta_max=max(deltas)))
    write_csv(output / "stage1_primary.csv", summary)
    if geq_metrics:
        write_csv(output / "geq.csv", geq_metrics)
        composition = {Path(spec["file"]).stem: spec["id"] for spec, _ in rotations}
        grouped = []
        for method in METHODS:
            for count in COMPOSITIONS:
                rows = [r for r in geq_metrics if r["method"] == method and composition.get(r["split"]) == count]
                item = dict(backbone=backbone, method=method, id=count, ood=320 - count)
                for metric in ("H", "D", "delta_AUROC", "fusion_r85_tpr", "fusion_r85_tnr"):
                    values = [r[metric] for r in rows]
                    item.update({metric+"_mean": statistics.mean(values), metric+"_min": min(values), metric+"_max": max(values)})
                grouped.append(item)
        write_csv(output / "geq_composition.csv", grouped)
    dump_json(output / "evaluation_inputs.json", {
        "checkpoints": input_hashes,
        "rotation_manifest_sha256": sha256(rotation_root / "manifest.json"),
        "union_sha256": sha256(rotation_root / "union.jsonl"),
        "val_sha256": sha256(work_root / "data/annotations/val.jsonl"),
        "fixed_test_sha256": sha256(work_root / "data/annotations/test.jsonl"),
        "stage1_only": stage1_only,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--rotation-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backbone", choices=BACKBONE_GROUPS["all"], required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stage1-only", action="store_true")
    args = parser.parse_args()
    root = args.work_root.resolve()
    rotation_root = args.rotation_root or root / "rotation20"
    output = args.output or rotation_root / "results" / args.backbone
    run(root, rotation_root, output, args.backbone, args.device, args.stage1_only)


if __name__ == "__main__":
    main()
