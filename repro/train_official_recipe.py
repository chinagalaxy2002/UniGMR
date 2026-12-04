"""Train Stage-1 +DMMA under the *official Baseline* training recipe (same bs / lr / epoch cap / patience).

Configs live in configs/dmma_official_recipe/<backbone>.json and differ from configs/dmma_main only in
`protocol.{batch_size,learning_rate,max_epochs,patience}`; all DMMA hyper-parameters are unchanged.
Selection is by validation mAP; test labels are never opened.
"""
import argparse
from pathlib import Path

from common import BACKBONES, ROOT, configure_data, output_dir, read, setup_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    setup_sources(None)
    import torch
    from soccergmr.io import fingerprint
    from soccergmr.train import train

    torch.set_num_threads(2)
    config = configure_data(read(ROOT / "configs/dmma_official_recipe" / f"{args.backbone}.json"), "val")
    config["_method"] = "e9"
    config["architecture"]["use_query_cgp"] = False
    config["protocol"]["workers"] = 0
    config.pop("identity", None)
    config["identity"] = fingerprint(config)
    p = config["protocol"]
    print(f"[official-recipe] {args.backbone}: bs={p['batch_size']} lr={p['learning_rate']} "
          f"max_epochs={p['max_epochs']} patience={p['patience']}", flush=True)
    out = output_dir(args.output, "dmma_official_recipe") / args.backbone / "dmma"
    print(train(config, out, "gmr", args.device, None, args.resume))


if __name__ == "__main__":
    main()
