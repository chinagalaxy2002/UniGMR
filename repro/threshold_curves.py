"""Reproduce Figures 4 and 5 from published curve points or archived predictions."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MultipleLocator, StrMethodFormatter
import numpy as np
from scipy.special import expit

from common import ASSETS, RECORDED, RESULTS, output_dir, setup_sources

setup_sources()
from metrics import GRID, aligned_predictions, localization_scores, logit_feature
from soccergmr.io import sha256

SPLITS = {"test_standard": "Standard", "test_full": "Full-Decodable"}
METHODS = ("Baseline", "UniGMR")
trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
RETUNED = ("bm_detr", "uvcom")
CONTINUOUS_REEXPORT = ("moment_detr", "qd_detr", "cg_detr", "sim_detr", "eatr")
BACKBONES = {
    "moment_detr": "Moment-DETR",
    "qd_detr": "QD-DETR",
    "cg_detr": "CG-DETR",
    "sim_detr": "Sim-DETR",
    "eatr": "EaTR",
    "bm_detr": "BM-DETR",
    "bam_detr": "BAM-DETR",
    "uvcom": "UVCOM",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def calibrate(probability, params):
    return expit(params["a"] * logit_feature(probability).ravel() + params["b"])


def baseline(bb, split, truth, labels_sha, val_sha, model_sha):
    selection = RECORDED / "geq_selection_20261119/outputs/baseline/auroc"
    old = selection / "predictions" / bb / split
    if bb in RETUNED:
        native = RECORDED / "baseline_dmma_budget_20261119/outputs/icme_test" / bb
        record = read_json(native / "paper_metrics.json")
        label_hash = record["splits"][split]["labels_sha256"]
        weight_hash = record["checkpoint"]["best_sha256"]
        params = record["validation_fit"]["platt"]
        prediction_file = native / split / "predictions.jsonl"
        expected = record["splits"][split]["cal_gmiou1_auc"]
    else:
        record = read_json(old / "metrics.json")
        fitted = read_json(selection / "operating_points" / f"{bb}.json")
        label_hash = record["labels_sha256"]
        weight_hash = record["baseline_sha256"]
        if (fitted["checkpoint"]["baseline_sha256"], fitted["validation_labels_sha256"]) != (model_sha, val_sha):
            raise ValueError(f"Unexpected Baseline calibration provenance for {bb}")
        params = fitted["fitted"]["baseline"]["platt"]
        prediction_file = old / "baseline.jsonl"
        expected = next(item["cal_gmiou1_auc"] for item in fitted["results"]
                        if item["split"] == split and item["method"] == "baseline")
    if (label_hash, weight_hash) != (labels_sha, model_sha):
        raise ValueError(f"Unexpected Baseline test provenance for {bb}/{split}")
    rows, raw, _ = aligned_predictions(read_jsonl(prediction_file), truth)
    meta = {"base_sha256": weight_hash, "calibration": params, "prediction_sha256": sha256(prediction_file)}
    if bb in CONTINUOUS_REEXPORT:
        directory = RECORDED / "continuous_baseline" / bb / split
        continuous = directory / "continuous.jsonl"
        record = read_json(directory / "provenance.json")
        if (record["sha256"], record["labels_sha256"]) != (model_sha, labels_sha):
            raise ValueError(f"Unexpected continuous Baseline provenance for {bb}/{split}")
        rows, reexported, _ = aligned_predictions(read_jsonl(continuous), truth)
        if not np.allclose(reexported, raw, rtol=0, atol=1e-4):
            raise ValueError(f"Baseline scores changed in continuous re-export: {bb}/{split}")
        meta["continuous_prediction_sha256"] = sha256(continuous)
        expected = next(float(row["gmiou1_auc"]) for row in read_csv(RESULTS / "threshold_curves/curve_auc.csv")
                        if (row["backbone"], row["split"], row["method"]) == (bb, split, "Baseline"))
    return rows, calibrate(raw, params), expected, meta


def unigmr(archive, params, bb, split, truth, labels_sha, val_sha, model_sha, head_sha, expected):
    prefix = f"results/predictions/{bb}/{split}/"
    meta = json.loads(archive.read(prefix + "metrics.json"))
    if (meta["dmma_sha256"], meta["geq_sha256"], meta["labels_sha256"],
            params["validation_labels_sha256"]) != (model_sha, head_sha, labels_sha, val_sha):
        raise ValueError(f"Unexpected UniGMR provenance for {bb}/{split}")
    parts = []
    for name in ("dmma", "frozen_geq"):
        rows = [json.loads(line) for line in archive.read(prefix + name + ".jsonl").splitlines()]
        parts.append(aligned_predictions(rows, truth))
    (left, dmma, _), (right, geq, _) = parts
    if any(a["pred_relevant_windows"] != b["pred_relevant_windows"] for a, b in zip(left, right, strict=True)):
        raise ValueError(f"Fusion inputs differed in localization proposals for {bb}/{split}")
    w = [params["w_dmma"], params["w_geq"]]
    if any(weight < 0 for weight in w):
        raise ValueError(f"Expected non-negative fusion weights for {bb}")
    fused = expit(np.column_stack((logit_feature(dmma), logit_feature(geq))) @ w + params["intercept"])
    platt = params["working_points_and_platt"]["platt"]
    return left, calibrate(fused, platt), expected, {
        "base_sha256": model_sha, "geq_sha256": head_sha, "fusion_weights": w,
        "fusion_intercept": params["intercept"], "calibration": platt,
    }


def curve(predictions, probability, truth):
    closed, top1, top3 = localization_scores(predictions, truth)
    accept = probability[:, None] >= GRID
    return 100 * np.stack([np.where(accept, opened[:, None], closed[:, None]).mean(axis=0)
                          for opened in (top1, top3)])


def calculate(output):
    assets = ASSETS
    model_table = {(row["backbone"], row["method"]): row for row in read_csv(RESULTS / "table_methods.csv")}
    hashes = {row["artifact"]: row["sha256"] for row in read_csv(RESULTS / "checkpoints.csv")}
    backbones = [bb for bb, method in model_table if method == "UniGMR"]
    if len(backbones) != 8:
        raise ValueError("Expected eight Table I backbones")
    fusion_table = {(row["backbone"], row["split"]): float(row["cal_gmiou1_auc"])
                    for row in read_csv(assets / "evidence/fusion_nonnegative/test_per_backbone.csv")
                    if row["method"] == "nonnegative"}
    vals = assets / "data/labels/val.jsonl"
    val_sha = sha256(vals)
    source_file = assets / "evidence/delivery/DMMA_GEQ_AUROC_test_results_20261119.zip"
    actual_archive_sha = sha256(source_file)
    provenance = {"validation_sha256": val_sha, "prediction_archive_sha256": actual_archive_sha,
                  "grid": GRID.tolist(), "models": []}
    if actual_archive_sha != read_json(assets / "evidence/fusion_nonnegative/complete.json")["prediction_archive_sha256"]:
        raise ValueError("Prediction archive hash differs from the Table I fusion")
    table = read_csv(RESULTS / "table_replay_audit.csv")
    expected_macro = {(r["split"], r["method"]): float(r["latex"]) for r in table
                      if r["table"] == "table1_main" and r["backbone"] == "macro" and r["metric"] == "cal_gmiou1_auc"
                      and r["method"] in METHODS}
    observed = {}
    with ZipFile(source_file) as archive:
        for split in SPLITS:
            label_file = assets / "data/labels" / f"{split}.jsonl"
            truth = read_jsonl(label_file)
            labels_sha = sha256(label_file)
            expected_count = {"test_standard": 1036, "test_full": 2970}[split]
            if len(truth) != expected_count:
                raise ValueError(f"Expected {expected_count} queries on {split}")
            for bb in backbones:
                base = model_table[bb, "Baseline"]
                fused = model_table[bb, "UniGMR"]
                params = read_json(RESULTS.parent / fused["fusion"])
                if (params["base"], params["geq_head"]) != (fused["base"], fused["head"]):
                    raise ValueError(f"Fusion file names different checkpoints for {bb}")
                inputs = (
                    baseline(bb, split, truth, labels_sha, val_sha, hashes[base["base"]]),
                    unigmr(archive, params, bb, split, truth, labels_sha, val_sha, hashes[fused["base"]],
                           hashes[fused["head"]], fusion_table[bb, split]),
                )
                for method, (predictions, p, expected_auc, meta) in zip(METHODS, inputs, strict=True):
                    values = curve(predictions, p, truth)
                    got = float(trapezoid(values[0], GRID))
                    if abs(got - expected_auc) > 1e-8:
                        raise ValueError(f"Table I AUC mismatch for {bb}/{split}/{method}: {got} vs {expected_auc}")
                    observed[split, bb, method] = values
                    provenance["models"].append(dict(split=split, backbone=bb, method=method,
                                                     labels_sha256=labels_sha, **meta))
    points, aucs = [], []
    for split in SPLITS:
        for method in METHODS:
            macro = np.stack([observed[split, bb, method] for bb in backbones]).mean(axis=0)
            auc = float(trapezoid(macro[0], GRID))
            if f"{auc:.2f}" != f"{expected_macro[split, method]:.2f}":
                raise ValueError(f"{split}/{method} macro G-mIoU@1 AUC did not reproduce Table I")
    for bb in BACKBONES:
        for split in SPLITS:
            for method in METHODS:
                values = observed[split, bb, method]
                auc1, auc3 = trapezoid(values, GRID, axis=-1)
                aucs.append(dict(backbone=bb, split=split, method=method, gmiou1_auc=auc1, gmiou3_auc=auc3))
                for i, tau in enumerate(GRID):
                    points.append(dict(backbone=bb, split=split, method=method, threshold=f"{tau:.2f}",
                                       gmiou1=values[0, i], gmiou3=values[1, i]))
    write_csv(output / "threshold_curves.csv", points)
    write_csv(output / "curve_auc.csv", aucs)
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return observed


def plot(values, output, formats):

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8.5,
        "font.weight": "normal", "axes.labelsize": 8.5, "axes.titlesize": 8.0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65,
        "xtick.labelsize": 7.2, "ytick.labelsize": 7.5, "legend.fontsize": 8.7,
        "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    styles = {
        "Baseline": dict(color="#515962", linewidth=1.15, linestyle=(0, (4.0, 2.4))),
        "UniGMR": dict(color="#0668A6", linewidth=1.38, linestyle="-"),
    }
    y_max = 10 * np.ceil((max(v.max() for v in values.values()) + 1) / 10)
    backbones = list(BACKBONES)
    for first in (0, 4):
        section = backbones[first:first + 4]
        fig, grid = plt.subplots(4, 4, figsize=(7.16, 6.30), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.165, right=0.973, bottom=0.08, top=0.855, wspace=0.19, hspace=0.20)
        for row, bb in enumerate(section):
            for dataset, split in enumerate(SPLITS):
                for index, rank in enumerate((1, 3)):
                    col = dataset * 2 + index
                    ax = grid[row, col]
                    for method in METHODS:
                        ax.plot(GRID, values[split, bb, method][index], **styles[method])
                    ax.set(xlim=(0, 1), ylim=(0, y_max))
                    ax.set_axisbelow(True)
                    ax.grid(axis="y", color="#DDE2E6", linewidth=0.45)
                    ax.yaxis.set_major_locator(MultipleLocator(20))
                    ax.xaxis.set_major_locator(FixedLocator((0, .25, .5, .75, 1)))
                    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
                    ax.tick_params(length=2.2, width=0.55, pad=2.4)
                    if row == 0:
                        ax.set_title(f"G-mIoU@{rank} (%)", pad=4.5, color="#263444")
            slot = grid[row, 0].get_position()
            fig.text(0.016, (slot.y0 + slot.y1) / 2, BACKBONES[bb], fontsize=8.9,
                     ha="left", va="center", weight="semibold", color="#172530")
        for dataset, title in enumerate(SPLITS.values()):
            left = grid[0, dataset * 2].get_position().x0
            right = grid[0, dataset * 2 + 1].get_position().x1
            fig.text((left + right) / 2, 0.915, title, ha="center", va="center", fontsize=9.3, weight="semibold")
        center = (grid[0, 0].get_position().x0 + grid[0, -1].get_position().x1) / 2
        fig.text(center, 0.023, r"Calibrated presence threshold $\tau$", ha="center")
        fig.legend([Line2D([0], [0], **styles[m]) for m in METHODS], METHODS, loc="upper center",
                   bbox_to_anchor=(center, 0.995), ncol=2, handlelength=2.5, columnspacing=2.55)
        fig.canvas.draw()
        name = f"fig{4 + first // 4}_threshold_curves"
        for extension in formats:
            options = {"dpi": 600} if extension in ("png", "tiff") else {}
            if extension == "tiff":
                options["pil_kwargs"] = {"compression": "tiff_lzw"}
            fig.savefig(output / f"{name}.{extension}", **options)
        plt.close(fig)


def published_points():
    curves = {}
    for row in read_csv(RESULTS / "threshold_curves/threshold_curves.csv"):
        key = (row["split"], row["backbone"], row["method"])
        points = curves.setdefault(key, [])
        if len(points) >= len(GRID) or float(row["threshold"]) != GRID[len(points)].round(2):
            raise ValueError(f"Unexpected threshold grid for {key}")
        points.append([float(row["gmiou1"]), float(row["gmiou3"])])
    expected = {(split, backbone, method) for split in SPLITS for backbone in BACKBONES for method in METHODS}
    if curves.keys() != expected or any(len(points) != len(GRID) for points in curves.values()):
        raise ValueError("Published curve points do not cover all backbone, split, and method combinations")
    return {key: np.array(points).T for key, points in curves.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-predictions", action="store_true", help="Recompute curves from local archived exports")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--format", nargs="+", choices=("pdf", "png", "svg", "tiff"), default=["pdf"])
    args = parser.parse_args()
    output = output_dir(args.output, "threshold_curves")
    values = calculate(output) if args.from_predictions else published_points()
    plot(values, output, args.format)
    print(f"Wrote figures to {output}")


if __name__ == "__main__":
    main()
