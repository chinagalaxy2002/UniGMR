"""Benchmark the actual Table I UniGMR checkpoint pairs used in Tables V and IX."""

import argparse
from pathlib import Path
from statistics import mean, median
import time

from common import ROOT, asset, model_config, read, setup_sources, sha, table_entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("moment_detr", "cg_detr", "sim_detr", "bam_detr"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrent-training", action="store_true")
    args = parser.parse_args()
    setup_sources()
    import numpy as np
    import torch
    from scipy.special import expit
    from inference import load_model
    from soccergmr.backbones.registry import forward, get_spec
    from soccergmr.data import SoccerDataset, collate, move
    from soccergmr.io import dump_json

    torch.set_num_threads(2)
    entry = table_entry("unigmr", args.backbone)
    config = model_config(entry, "test_full")
    model = load_model(entry, config, args.device)
    fusion = read(ROOT / entry["fusion"])
    data = SoccerDataset(config, "test_full", get_spec(args.backbone))
    inputs = []
    for i in np.linspace(0, len(data) - 1, 120, dtype=int):
        metas, batch, _ = collate([data[int(i)]])
        inputs.append((metas, move(batch, args.device)))

    def run(metas, batch):
        out = forward(model, args.backbone, batch, metas=metas)
        base = out["native_output"]
        dmma = base.get("pred_exist_logits", base.get("pred_exist_logit")).reshape(-1).sigmoid().item()
        geq = out["geq_logit"].reshape(-1).sigmoid().item()
        logits = np.log(p := np.clip([dmma, geq], 1e-6, 1 - 1e-6)) - np.log1p(-p)
        return expit(logits @ [fusion["w_dmma"], fusion["w_geq"]] + fusion["intercept"])

    times = []
    with torch.inference_mode():
        for metas, batch in inputs[:20]:
            run(metas, batch)
        for metas, batch in inputs:
            torch.cuda.synchronize(args.device)
            start = time.perf_counter()
            run(metas, batch)
            torch.cuda.synchronize(args.device)
            times.append(1000 * (time.perf_counter() - start))
    record = {"backbone": args.backbone, "split": "test_full", "queries": len(times), "batch_size": 1,
              "warmup_queries": 20, "gpu": torch.cuda.get_device_name(args.device),
              "concurrent_training": args.concurrent_training,
              "timing_scope": "synchronized native forward, GEQ and probability fusion; features already on device",
              "parameters": sum(p.numel() for p in model.parameters()),
              "latency_mean_ms": mean(times), "latency_median_ms": median(times),
              "base_sha256": sha(asset(entry["base"])), "geq_sha256": sha(asset(entry["head"])),
              "fusion_sha256": sha(ROOT / entry["fusion"])}
    dump_json(args.output / f"{args.backbone}.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    main()
