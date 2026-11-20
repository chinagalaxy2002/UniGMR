#!/usr/bin/env python3
"""Choose a UVCOM fusion weight by video-grouped validation at R85."""

import csv
from zipfile import ZipFile

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from fusion_nonnegative import (
    ARCHIVE, C, HERE, INPUTS, SPLITS, bounded_fit, load_pair, write_csv,
)
from metrics import auc, confusion, fit, localization_scores, score
from soccergmr.io import dump_json, read_json, read_jsonl, sha256

OUTPUT = HERE / "outputs/fusion_r85_cv"
BACKBONE = "uvcom"
ALPHAS = tuple(i / 10 for i in range(11))
DMMA, GEQ = "alpha_0.0", "alpha_1.0"
REFERENCE = "nonnegative_bce"
TARGET = 85
FOLD_SEED = 42


def calibrate_heads(features, target):
    models = []
    for i in range(features.shape[1]):
        model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=2000, tol=1e-10)
        model.fit(features[:, i:i + 1], target)
        if model.n_iter_[0] >= model.max_iter or not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_).all():
            raise RuntimeError(f"Head {i} Platt fit did not converge")
        models.append((float(model.coef_[0, 0]), float(model.intercept_[0])))
    return np.asarray(models)


def mix(features, heads, alpha):
    probabilities = expit(features * heads[:, 0] + heads[:, 1])
    return probabilities @ np.array([1 - alpha, alpha])


def threshold85(probability, target):
    positives = probability[target]
    index = (100 - TARGET) * (len(positives) - 1) // 100
    return float(np.partition(positives, index)[index])


def operating(probability, target, localization, accept):
    closed, top1, _ = localization
    tpr, tnr = confusion(accept, target)
    return {
        "r85_gmiou1": 100 * np.where(accept, top1, closed).mean(),
        "r85_tpr": 100 * tpr, "r85_tnr": 100 * tnr,
        "direct_gmiou1_auc": 100 * auc(probability, closed, top1),
        "direct_gmiou1_at05": 100 * np.where(probability >= 0.5, top1, closed).mean(),
        "auroc": 100 * roc_auc_score(target, probability),
        "bce": log_loss(target, probability),
    }


def select_candidate(rows):
    # Require pooled held-out recall of at least 85%. Keep an interior mixture
    # only if it beats both individual heads on strictly more than half the folds.
    def meets_recall(row):
        return row["r85_tpr"] >= TARGET

    def quality(row):
        return row["r85_gmiou1"], row["r85_tnr"], row["direct_gmiou1_auc"]

    endpoints = [row for row in rows if row["candidate"] in (DMMA, GEQ)]
    candidates = [row for row in rows if row["candidate"] != REFERENCE]
    interior = [row for row in candidates if 0 < row["alpha_geq"] < 1]
    best_interior = max((row for row in interior if meets_recall(row)), key=quality, default=None)
    best_endpoint = max((row for row in endpoints if meets_recall(row)), key=quality, default=None)
    eligible = [row for row in candidates if meets_recall(row) and (
        row["candidate"] in (DMMA, GEQ) or row["folds_beating_both_heads"] >= 3
    )]
    if eligible:
        return max(eligible, key=quality), best_interior, best_endpoint, "met_recall"
    # Expose explicitly that even the best fallback missed the recall target.
    return max(endpoints, key=lambda row: (row["r85_tpr"], *quality(row))), best_interior, best_endpoint, "recall_target_not_met"


def main():
    inputs = read_json(INPUTS)["datasets"]
    val_entry = inputs["val"]
    if sha256(val_entry["path"]) != val_entry["sha256"]:
        raise ValueError("Validation label hash changed")
    labels = {"val": read_jsonl(val_entry["path"])}
    fusion_ref = HERE / "outputs/fusion_nonnegative"
    fusion_metadata = read_json(fusion_ref / "complete.json")
    source_hash = sha256(ARCHIVE)
    if source_hash != fusion_metadata["prediction_archive_sha256"] or C != fusion_metadata["C"]:
        raise ValueError("The nonnegative reference used a different prediction archive or C")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE) as archive:
        val_rows, x, y = load_pair(archive, labels, BACKBONE, "val")
        loc = localization_scores(val_rows, labels["val"])
        groups = np.array([row["vid"] for row in labels["val"]])
        names = {f"alpha_{alpha:.1f}": alpha for alpha in ALPHAS}
        probabilities = {name: np.full(len(y), np.nan) for name in (*names, REFERENCE)}
        decisions = {name: np.zeros(len(y), dtype=bool) for name in probabilities}
        assignments = np.zeros(len(y), dtype=int)
        fold_metrics = {}
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=FOLD_SEED)
        for fold, (train, held) in enumerate(splitter.split(x, y, groups), 1):
            if set(groups[train]) & set(groups[held]) or np.any(assignments[held]):
                raise RuntimeError("Validation folds overlap")
            if len(np.unique(y[train])) != 2 or len(np.unique(y[held])) != 2:
                raise ValueError(f"Fold {fold} lacks both classes")
            assignments[held] = fold
            heads = calibrate_heads(x[train], y[train])
            parameters = bounded_fit(x[train], y[train])
            fold_probs = {name: mix(x, heads, alpha) for name, alpha in names.items()}
            fold_probs[REFERENCE] = expit(x @ parameters[:2] + parameters[2])
            for name, p in fold_probs.items():
                threshold = threshold85(p[train], y[train])
                probabilities[name][held], decisions[name][held] = p[held], p[held] >= threshold
                fold_metrics[fold, name] = {
                    "fold": fold, "candidate": name, "alpha_geq": names.get(name),
                    "held_queries": len(held), "held_videos": len(set(groups[held])),
                    "held_positives": int(y[held].sum()), "r85_threshold": threshold,
                    **operating(p[held], y[held], tuple(v[held] for v in loc), decisions[name][held]),
                }

        if not assignments.all() or any(not np.isfinite(p).all() for p in probabilities.values()):
            raise RuntimeError("Missing held-out predictions")
        cv = [{
            "candidate": name, "alpha_geq": names.get(name),
            **operating(p, y, loc, decisions[name]),
            "folds_beating_both_heads": sum(
                fold_metrics[fold, name]["r85_gmiou1"]
                > max(fold_metrics[fold, endpoint]["r85_gmiou1"] for endpoint in (DMMA, GEQ)) + 1e-12
                for fold in range(1, 6)
            ),
        } for name, p in probabilities.items()]
        selected, interior, endpoint, status = select_candidate(cv)
        heads = calibrate_heads(x, y)
        with (fusion_ref / "validation_coefficients.csv").open(newline="", encoding="utf-8") as stream:
            reference = next(row for row in csv.DictReader(stream)
                             if row["backbone"] == BACKBONE and row["method"] == "nonnegative")
        ref = np.array([float(reference[key]) for key in ("w_dmma", "w_geq", "intercept")])
        if not np.allclose(ref, bounded_fit(x, y), atol=1e-9, rtol=1e-8):
            raise ValueError("Stored full-validation nonnegative coefficients differ")
        predictors = {
            "dmma_raw": lambda features: expit(features[:, 0]),
            "geq_raw": lambda features: expit(features[:, 1]),
            "dmma_platt": lambda features: mix(features, heads, 0),
            "geq_platt": lambda features: mix(features, heads, 1),
            REFERENCE: lambda features: expit(features @ ref[:2] + ref[2]),
            "selected_r85": lambda features: mix(features, heads, selected["alpha_geq"]),
        }
        points = {name: fit(predict(x), y) for name, predict in predictors.items()}
        write_csv(OUTPUT / "validation_cv.csv", cv)
        write_csv(OUTPUT / "validation_per_fold.csv", list(fold_metrics.values()))
        write_csv(OUTPUT / "validation_fold_assignments.csv", [
            {"qid": row["qid"], "vid": row["vid"], "fold": fold}
            for row, fold in zip(labels["val"], assignments, strict=True)
        ])
        dump_json(OUTPUT / "validation_selection.json", {
            "backbone": BACKBONE, "prediction_archive_sha256": source_hash,
            "validation_sha256": val_entry["sha256"], "validation_queries": len(y),
            "validation_videos": len(set(groups)), "fold_seed": FOLD_SEED,
            "selection_rule": "Maximize pooled held-out R85 G-mIoU@1 subject to TPR >= 85%; "
                              "interior mixes must beat both endpoints in at least 3/5 folds; "
                              "ties prefer higher TNR and then direct AUC; fallback to highest-TPR endpoint",
            "selection_status": status, "selected": selected, "best_interior": interior,
            "best_endpoint_meeting_recall": endpoint, "nonnegative_C": C,
            "head_platt": dict(zip(("dmma", "geq"), heads.tolist(), strict=True)),
            "working_points": {name: fitted.record() for name, fitted in points.items()},
        })

        # Test labels and predictions are first read after the weight and thresholds are locked.
        tests = []
        for split in SPLITS:
            entry = inputs[split]
            if sha256(entry["path"]) != entry["sha256"]:
                raise ValueError(f"Label hash changed: {split}")
            labels[split] = read_jsonl(entry["path"])
            rows, features, target = load_pair(archive, labels, BACKBONE, split)
            localization = localization_scores(rows, labels[split])
            for name, predict in predictors.items():
                p = predict(features)
                accepted = p >= points[name].recall[TARGET]["threshold"]
                tests.append({
                    "split": split, "method": name,
                    **operating(p, target, localization, accepted),
                    **score(points[name], p, target, localization),
                })
        write_csv(OUTPUT / "test_metrics.csv", tests)
        dump_json(OUTPUT / "complete.json", {
            "status": "complete", "selection": selected["candidate"], "test_rows": len(tests),
            "test_label_sha256": {split: inputs[split]["sha256"] for split in SPLITS},
        })
    print(f"Selected {selected['candidate']} ({status}). Results in {OUTPUT}")


if __name__ == "__main__":
    main()
