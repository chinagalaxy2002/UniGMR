"""Render the published Soccer-GMR macro results using the committed CSV."""

from common import RESULTS, rows

METRICS = ("mAP", "AUROC", "r85_gmiou1", "cal_gmiou1_auc")
METHODS = ("Baseline", "+ DMMA", "UniGMR")
SPLITS = {"test_standard": "Standard", "test_full": "Full-Decodable"}


def main():
    audit = rows(RESULTS / "table_replay_audit.csv")
    macro = {(row["split"], row["method"], row["metric"]): float(row["latex"])
             for row in audit if row["table"] == "table1_main" and row["backbone"] == "macro"}
    print("| Split | Method | mAP | AUROC | R85 G-mIoU@1 | Cal. G-mIoU@1 AUC |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for split, name in SPLITS.items():
        for method in METHODS:
            values = " | ".join(f"{macro[split, method, metric]:.2f}" for metric in METRICS)
            print(f"| {name} | {method} | {values} |")


if __name__ == "__main__":
    main()
