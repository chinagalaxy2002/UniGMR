#!/usr/bin/env python3
"""Reproduce Main Table 3(a) / Supp. Table S8 (QV-M^2-GMR) and Table 3(b) (FlashVTG-GMR).

Delegates cleanly to `unigmr.qvm2.run_qvm2_eval` (17 video-disjoint splits across
5 ID/OOD negative-mix tiers for Moment-DETR, CG-DETR, Sim-DETR) and
`unigmr.flashvtg.{run_flashvtg_prepare, run_flashvtg_eval}` (non-DETR Stage-2 GEQ
transfer on Soccer-GMR Full-Decodable with frozen spans).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from unigmr.evaluation.inference import normalize_devices
from unigmr.flashvtg import run_flashvtg_eval, run_flashvtg_prepare
from unigmr.io import dump_json
from unigmr.paths import QVM2_BACKBONES, ensure_output_dir
from unigmr.qvm2 import run_qvm2_eval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("all", "qvm2", "flashvtg"), default="all")
    parser.add_argument("--backbones", nargs="+", choices=QVM2_BACKBONES, default=list(QVM2_BACKBONES))
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument(
        "--jobs-per-device",
        type=int,
        default=4,
        help="Concurrent process-isolated inference jobs per GPU (default: 4)",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--replay-flashvtg", action="store_true", help="CPU-only replay from recorded/flashvtg/")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    devices = normalize_devices(args.devices)
    out_root = ensure_output_dir(args.output, "table3_transfer")
    summary = {}
    all_passed = True

    if args.part in ("all", "qvm2"):
        print(f"[table3a/S8] Running QV-M^2-GMR 17-split evaluation on {devices}...", flush=True)
        qvm2_out = out_root / "qvm2"
        qres = run_qvm2_eval(
            output_dir=qvm2_out,
            backbones=args.backbones,
            devices=devices,
            jobs_per_device=args.jobs_per_device,
            skip_existing=args.skip_existing,
            verify=args.verify,
        )
        summary["qvm2"] = qres.get("verification", {"passed": True})
        all_passed = all_passed and bool(summary["qvm2"].get("passed", True))

    if args.part in ("all", "flashvtg"):
        fvtg_out = out_root / "flashvtg"
        if args.replay_flashvtg:
            from unigmr.flashvtg import run_flashvtg_replay

            print("[table3b] Running FlashVTG-GMR CPU replay from recorded predictions...", flush=True)
            fres = run_flashvtg_replay(output_dir=fvtg_out, verify=args.verify)
        else:
            print(f"[table3b] Running FlashVTG-GMR Stage-2 GEQ evaluation on {devices[0]}...", flush=True)
            run_flashvtg_prepare(output_dir=fvtg_out, published_head=True)
            fres = run_flashvtg_eval(
                output_dir=fvtg_out,
                published_head=True,
                criterion="auroc",
                device=devices[0],
                splits=None,
                skip_existing=args.skip_existing,
                verify=args.verify,
            )
        summary["flashvtg"] = fres.get("verification", {"passed": True})
        all_passed = all_passed and bool(summary["flashvtg"].get("passed", True))

    dump_json(out_root / "table3_summary.json", summary)
    if args.verify and not all_passed:
        sys.exit(1)
    print(f"[table3] Complete -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
