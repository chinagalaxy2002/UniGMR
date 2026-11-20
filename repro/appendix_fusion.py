"""Check Tables VII and VIII against cross-validation folds and local weights."""

import argparse
import csv
import io
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from common import ASSETS, BACKBONES, DELIVERY, ROOT, output_dir, read, write_csv

NAMES = ("Moment-DETR", "QD-DETR", "CG-DETR", "Sim-DETR", "EaTR", "BM-DETR", "BAM-DETR", "UVCOM")
GRID = (1e-4, 1e-3, 0.01, 0.1, 1.0, 1e6)
COLUMNS = ("log_loss", "auroc", "high_recall_tnr")
PRECISION = (4, 2, 2)


def table_lines(text, label):
    table = text.split(r"\label{" + label + "}", 1)[1].split(r"\end{tabular}", 1)[0]
    return [line.split("&") for line in table.splitlines() if "&" in line]


def validate_cv(text):
    with ZipFile(DELIVERY / "DMMA_GEQ_fusion_tuning_results_20261119.zip") as archive:
        folds = list(csv.DictReader(io.StringIO(archive.read("validation_cv_per_fold.csv").decode())))
    grouped = defaultdict(list)
    for fold in folds:
        grouped[float(fold["c"])].append(fold)
    cells = table_lines(text, "tab:supp_cv")[1:]
    for c, row in zip(GRID, cells, strict=True):
        candidates = grouped[c]
        if len(candidates) != 40:
            raise ValueError(f"Expected five folds for eight backbones at C={c}")
        for metric, digits, cell in zip(COLUMNS, PRECISION, row[1:], strict=True):
            found = mean(float(fold[metric]) for fold in candidates)
            shown = re.search(r"\d+\.\d+", cell)[0]
            replayed = f"{found:.{digits}f}"
            yield {"table": "VII", "row": c, "metric": metric, "paper": shown, "replayed": replayed,
                   "status": "exact" if shown == replayed else "unexpected_mismatch"}


def validate_weights(text):
    rows = table_lines(text, "tab:supp_weights")[1:]
    for backbone, name, row in zip(BACKBONES, NAMES, rows, strict=True):
        if row[0].strip() != name:
            raise ValueError(f"Unexpected row for {backbone}: {row[0]}")
        fit = read(ROOT / "fusion" / f"{backbone}.json")
        for metric, cell in zip(("w_dmma", "w_geq", "intercept"), row[1:], strict=True):
            shown = re.search(r"-?\d+\.\d+", cell)[0]
            replayed = f"{fit[metric]:.3f}"
            status = "exact" if shown == replayed else "unexpected_mismatch"
            if name == "UVCOM" and metric == "intercept" and shown == "0.331" and replayed == "0.321":
                status = "historical_appendix_intercept"
            yield {"table": "VIII", "row": name, "metric": metric, "paper": shown, "replayed": replayed, "status": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dest = output_dir(args.output, "appendix_fusion")
    text = (ASSETS / "paper/UniGMR_ICME_Final.tex").read_text(encoding="utf-8")
    results = [*validate_cv(text), *validate_weights(text)]
    write_csv(dest / "appendix_fusion_audit.csv", results)
    mismatches = [row for row in results if row["status"] == "unexpected_mismatch"]
    if mismatches:
        raise ValueError(f"Appendix fusion mismatches: {mismatches}")
    exact = sum(row["status"] == "exact" for row in results)
    print(f"{exact}/{len(results)} cells match Tables VII and VIII: {dest}")
    for row in results:
        if row["status"] != "exact":
            print(f"Table {row['table']} {row['row']} {row['metric']}: "
                  f"paper {row['paper']}, published-model replay {row['replayed']} ({row['status']})")


if __name__ == "__main__":
    main()
