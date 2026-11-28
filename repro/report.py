"""Render the published Soccer-GMR Table 1 macro results from results/main_tables/."""

from common import RESULTS, rows

METRICS = (
    ("mAP", "std_mAP", "full_mAP"),
    ("Multi.AP", "std_MultiAP", "full_MultiAP"),
    ("AUROC", "std_AUROC", "full_AUROC"),
    ("G@1 (R85)", "std_G1", "full_G1"),
    ("G-AUC", "std_GAUC", "full_GAUC"),
)
METHODS = ("Baseline", "+ DMMA", "UniGMR")


def main():
    table1 = rows(RESULTS / "main_tables/table1_main.csv")
    macro = {row["method"]: row for row in table1 if row["backbone"] == "macro"}
    header = " | ".join(label for label, _, _ in METRICS)
    align = " | ".join("---:" for _ in METRICS)
    print(f"| Split | Method | {header} |")
    print(f"| --- | --- | {align} |")
    for split_name, key_idx in (("Standard", 1), ("Full-Decodable", 2)):
        for method in METHODS:
            row = macro[method]
            values = " | ".join(f"{float(row[metric[key_idx]]):.2f}" for metric in METRICS)
            print(f"| {split_name} | {method} | {values} |")


if __name__ == "__main__":
    main()
