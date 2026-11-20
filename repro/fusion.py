"""Reproduce the stored nonnegative fusion and UVCOM R85 grouped validation."""

import argparse
from pathlib import Path
import sys

from common import DELIVERY, EXPERIMENTS, RESULTS, label, output_dir, rows, setup_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uvcom-r85", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dest = output_dir(args.output, "fusion")
    setup_sources()
    sys.path.insert(0, str(EXPERIMENTS / "uvcom_unigmr_audit_20261119"))
    import fusion_nonnegative as fusion
    fusion.ARCHIVE = DELIVERY / "DMMA_GEQ_AUROC_test_results_20261119.zip"
    fusion.ORIGINAL = DELIVERY / "DMMA_GEQ_fusion_tuning_results_20261119.zip"
    fusion.OUTPUT = dest / "outputs/fusion_nonnegative"
    inputs = {row["split"]: {"path": str(label(row["split"])), "sha256": row["sha256"]}
              for row in rows(RESULTS / "data_splits.csv")}
    from soccergmr.io import dump_json
    fusion.INPUTS = dest / "inputs.json"
    dump_json(fusion.INPUTS, {"datasets": inputs})
    fusion.main()
    if args.uvcom_r85:
        import fusion_r85_cv
        fusion_r85_cv.HERE = dest
        fusion_r85_cv.OUTPUT = dest / "outputs/fusion_r85_cv"
        fusion_r85_cv.main()


if __name__ == "__main__":
    main()
