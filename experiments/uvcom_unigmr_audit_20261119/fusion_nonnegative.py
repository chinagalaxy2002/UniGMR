#!/usr/bin/env python3
"""Compare constrained and original DMMA/GEQ fusion at the published C=0.01."""

import csv
import json
from pathlib import Path
from statistics import mean
import sys
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments/geq_operating_points_20261119")]

from metrics import aligned_predictions, fit, localization_scores, logit_feature, score
from soccergmr.io import dump_json, read_json, read_jsonl, sha256

ARCHIVE = ROOT / "delivery/DMMA_GEQ_AUROC_test_results_20261119.zip"
ORIGINAL = ROOT / "delivery/DMMA_GEQ_fusion_tuning_results_20261119.zip"
INPUTS = ROOT / "experiments/geq_selection_20261119/outputs/dmma/auroc_current/inputs.json"
OUTPUT = HERE / "outputs/fusion_nonnegative"
C = 0.01
SPLITS = ("test_standard", "test_full", "verbose")


def bounded_fit(features, target, c=C):
    y = target.astype(float)

    def objective(parameters):
        weights, intercept = parameters[:2], parameters[2]
        logit = features @ weights + intercept
        residual = expit(logit) - y
        loss = np.sum(np.logaddexp(0, logit) - y * logit) + weights @ weights / (2 * c)
        gradient = np.r_[features.T @ residual + weights / c, residual.sum()]
        return loss, gradient

    bounds = [(0, None), (0, None), (None, None)]
    last_msg = ""
    for method, opts in (
        ("L-BFGS-B", {"ftol": 1e-14, "gtol": 1e-9}),
        ("L-BFGS-B", {"ftol": 1e-10, "gtol": 1e-6}),
        ("L-BFGS-B", {"ftol": 1e-8, "gtol": 1e-4}),
        ("SLSQP", {"ftol": 1e-10, "maxiter": 500}),
    ):
        result = minimize(objective, np.zeros(3), method=method, jac=True, bounds=bounds, options=opts)
        if result.success and np.isfinite(result.x).all():
            x = result.x.copy()
            x[:2] = np.maximum(x[:2], 0.0)
            return x
        last_msg = str(result.message)
    raise RuntimeError(f"Nonnegative fusion did not converge: {last_msg}")


def load_pair(archive, labels, backbone, split):
    parts = []
    for method in ("dmma", "frozen_geq"):
        data = archive.read(f"results/predictions/{backbone}/{split}/{method}.jsonl")
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
        parts.append(aligned_predictions(rows, labels[split]))
    (left, dmma, target), (right, geq, _) = parts
    if any(a["pred_relevant_windows"] != b["pred_relevant_windows"] for a, b in zip(left, right)):
        raise ValueError(f"Localization differs for {backbone}/{split}")
    return left, np.column_stack((logit_feature(dmma), logit_feature(geq))), target


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    inputs = read_json(INPUTS)["datasets"]
    labels = {}
    for split in ("val", *SPLITS):
        entry = inputs[split]
        if sha256(entry["path"]) != entry["sha256"]:
            raise ValueError(f"Label hash changed: {split}")
        labels[split] = read_jsonl(entry["path"])
    with ZipFile(ORIGINAL) as archive:
        previous = {row["backbone"]: row["coefficients"]
                    for row in json.loads(archive.read("validation_fits.json"))
                    if row["method"] == "fusion_high_recall" and row["c"] == C}

    coefficients, results = [], []
    with ZipFile(ARCHIVE) as archive:
        backbones = json.loads(archive.read("results/summary_complete.json"))["backbones"]
        if len(backbones) != 8 or set(backbones) != set(previous):
            raise ValueError("Fusion backbone list differs from the original run")
        for backbone in backbones:
            _, val_features, y_val = load_pair(archive, labels, backbone, "val")
            old = previous[backbone]
            unbounded = np.array([old["w_dmma"], old["w_geq"], old["intercept"]])
            # A feasible unconstrained optimum is also optimal under these bounds.
            bounded = unbounded.copy() if np.all(unbounded[:2] >= 0) else bounded_fit(val_features, y_val)
            models = {"original": unbounded, "nonnegative": bounded}
            fitted = {}
            for method, params in models.items():
                p = expit(val_features @ params[:2] + params[2])
                fitted[method] = fit(p, y_val)
                coefficients.append({
                    "backbone": backbone, "method": method, "C": C,
                    "w_dmma": params[0], "w_geq": params[1], "intercept": params[2],
                    "validation_bce": log_loss(y_val, p), "validation_auroc": 100 * roc_auc_score(y_val, p),
                })
            for split in SPLITS:
                rows, features, target = load_pair(archive, labels, backbone, split)
                loc = localization_scores(rows, labels[split])
                closed, top1, _ = loc
                for method, params in models.items():
                    probability = expit(features @ params[:2] + params[2])
                    results.append({
                        "backbone": backbone, "split": split, "method": method,
                        "auroc": 100 * roc_auc_score(target, probability), "bce": log_loss(target, probability),
                        "direct_gmiou1_at05": 100 * np.where(probability >= 0.5, top1, closed).mean(),
                        **score(fitted[method], probability, target, loc),
                    })
    macro = []
    for split in SPLITS:
        for method in ("original", "nonnegative"):
            rows = [row for row in results if (row["split"], row["method"]) == (split, method)]
            macro.append({"split": split, "method": method, "backbones": len(rows),
                          **{key: mean(row[key] for row in rows) for key in list(rows[0])[3:]}})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "validation_coefficients.csv", coefficients)
    write_csv(OUTPUT / "test_per_backbone.csv", results)
    write_csv(OUTPUT / "test_macro.csv", macro)
    dump_json(OUTPUT / "complete.json", {
        "status": "complete", "backbones": backbones, "C": C,
        "constraint": "w_dmma >= 0, w_geq >= 0; intercept unrestricted",
        "prediction_archive_sha256": sha256(ARCHIVE), "original_fusion_archive_sha256": sha256(ORIGINAL),
        "working_points_fit": "Standard validation", "test_results": len(results),
    })
    print(f"Finished {len(results)} matched-score test results at C={C}")


if __name__ == "__main__":
    main()
