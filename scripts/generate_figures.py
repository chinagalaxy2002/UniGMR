#!/usr/bin/env python3
"""Generate publication figures (Fig. 1, Fig. 3, Fig. S1) from computed results and checkpoints.

- `fig1`:  Reads `table1_soccer_gmr_9bb.csv` and plots Full-Decodable N-Acc & M.AP bars.
- `fig3`:  Reads `table_s3_diagnostics.csv` and `table_s4_geq_fusion_9bb.csv` and plots 9-BB diagnostics.
- `figs1`: Extracts 10-slot Decoder Layer-1 cross-attention directly from BAM-DETR Baseline & +DMMA
           checkpoints and renders the linear-scale heatmap.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from unigmr.evaluation.visualization import generate_fig_s1, plot_fig1, plot_fig3
from unigmr.paths import RESULTS_DIR, ensure_output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", choices=("all", "fig1", "fig3", "figs1"), default="all")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory containing Table 1 / S3 / S4 CSVs (default: results/)",
    )
    parser.add_argument("--output", type=Path, default=None, help="Output directory (default: runs/figures)")
    parser.add_argument("--device", default="cuda:0", help="Device for Fig. S1 BAM-DETR attention extraction")
    parser.add_argument("--qid", default=None, help="Optional specific 2-moment Soccer-GMR test qid for Fig. S1")
    parser.add_argument("--split", default="test_standard", help="Split for Fig. S1 extraction")
    args = parser.parse_args()

    out_dir = ensure_output_dir(args.output, "figures")
    res_dir = args.results_dir.resolve()

    if args.figures in ("all", "fig1"):
        p1 = plot_fig1(table1_csv=res_dir / "table1_soccer_gmr_9bb.csv", output_dir=out_dir)
        print(f"[figures] Fig. 1 saved -> {p1['pdf']} | {p1['png']}", flush=True)

    if args.figures in ("all", "fig3"):
        p3 = plot_fig3(
            s3_csv=res_dir / "table_s3_diagnostics.csv",
            s4_csv=res_dir / "table_s4_geq_fusion_9bb.csv",
            output_dir=out_dir,
        )
        print(f"[figures] Fig. 3 saved -> {p3['pdf']} | {p3['png']}", flush=True)

    if args.figures in ("all", "figs1"):
        ps1 = generate_fig_s1(
            output_dir=out_dir,
            qid=args.qid,
            split=args.split,
            device=args.device,
            isolated=True,
        )
        print(f"[figures] Fig. S1 saved -> {ps1['png']} | {ps1['pdf']}", flush=True)


if __name__ == "__main__":
    main()
