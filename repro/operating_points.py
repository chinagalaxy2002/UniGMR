"""Recompute R85/R90, Youden and Platt metrics from recorded GEQ predictions."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from common import BACKBONES, RECORDED, TESTS, label, output_dir, read_lines, setup_sources, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", nargs="+", choices=BACKBONES, default=BACKBONES)
    parser.add_argument("--split", nargs="+", choices=TESTS, default=TESTS[:2] + ("verbose",))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    setup_sources()
    from metrics import aligned_predictions, fit, localization_scores, score
    from sklearn.metrics import roc_auc_score

    outputs = RECORDED / "geq_selection_20261119/outputs"
    truth = {split: read_lines(label(split)) for split in ("val", *args.split)}
    records = []
    for variant in ("baseline", "dmma"):
        criterion = "auroc_current" if variant == "dmma" else "auroc"
        for backbone in args.backbone:
            directory = outputs / variant / criterion / "predictions" / backbone
            points = {}
            for method in (variant, "frozen_geq"):
                _, p, y = aligned_predictions(read_lines(directory / "val" / f"{method}.jsonl"), truth["val"])
                points[method] = fit(p, y)
            for split in args.split:
                truth_rows = truth[split]
                control = None
                for method in (variant, "frozen_geq"):
                    pred, p, y = aligned_predictions(read_lines(directory / split / f"{method}.jsonl"), truth_rows)
                    proposals = [row["pred_relevant_windows"] for row in pred]
                    if control is None:
                        control = proposals
                        loc = localization_scores(pred, truth_rows)
                    elif control != proposals:
                        raise ValueError(f"Localization is not identical for {variant}/{backbone}/{split}")
                    records.append({"variant": variant, "criterion": criterion, "backbone": backbone, "split": split,
                                    "method": method, "queries": len(y), "auroc": 100 * roc_auc_score(y, p),
                                    **score(points[method], p, y, loc)})
    destination = output_dir(args.output, "operating_points/paper")
    write_csv(destination / "per_backbone.csv", records)
    groups = defaultdict(list)
    dimensions = ("variant", "criterion", "split", "method")
    for row in records:
        groups[tuple(row[key] for key in dimensions)].append(row)
    metrics = [key for key in records[0] if key not in (*dimensions, "backbone", "queries")]
    macro = [{**dict(zip(dimensions, keys)), "backbones": len(group),
              **{m: mean(row[m] for row in group) for m in metrics}}
             for keys, group in groups.items()]
    write_csv(destination / "macro.csv", macro)
    print(f"{len(records)} evaluations, {len(macro)} macro rows: {destination}")


if __name__ == "__main__":
    main()
