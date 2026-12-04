"""Recreate the BM-DETR or UVCOM Baseline branch from its original training state."""

import argparse
from pathlib import Path
import shutil

from common import asset, model_config, output_dir, setup_sources, sha, table_entry

START_EPOCHS = {"bm_detr": 17, "uvcom": 55}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=START_EPOCHS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-epochs", type=int, default=400)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true", help="Verify the original optimizer, seed and training budget")
    args = parser.parse_args()
    if args.max_epochs < 1 or args.patience < 1:
        parser.error("--max-epochs and --patience must be positive")
    source = table_entry("baseline-original", args.backbone)
    continuation = table_entry("baseline", args.backbone)
    setup_sources(continuation["base"])
    from soccergmr import checkpoint
    from soccergmr.backbones.registry import get_spec
    from soccergmr.data import SoccerDataset
    from soccergmr.io import dump_json, fingerprint
    from soccergmr.train import train

    original = asset(source["base"])
    state = checkpoint.load(original, stage="gmr")
    start = START_EPOCHS[args.backbone]
    if state["epoch"] != start:
        raise ValueError(f"Wrong original epoch: {state['epoch']}")
    if args.max_epochs < start:
        parser.error(f"--max-epochs must be at least the source checkpoint epoch ({start})")
    for key in ("optimizer", "rng", "selector"):
        if key not in state:
            raise ValueError(f"Original checkpoint is missing {key}")
    config = model_config(continuation, "val")
    # Preserve the original optimizer and data-loader settings on the new branch.
    config["protocol"] = {**state["config"]["protocol"], "max_epochs": args.max_epochs, "patience": args.patience}
    config.pop("identity", None)
    config["identity"] = fingerprint(config)
    # Legacy checkpoints omit Selector.mode; its dataclass default is "min",
    # but Stage-1 Baseline is selected by maximizing validation mAP.
    state["selector"]["metric"] = "Val mAP"
    state["selector"]["mode"] = "max"
    state["selector"]["patience"] = args.patience
    print(
        f"{args.backbone}: resume {original.name} at epoch {start}, target {args.max_epochs}, "
        f"patience {args.patience}; selector={state['selector']}; SHA-256 {sha(original)}",
        flush=True,
    )
    if args.dry_run:
        return
    destination = output_dir(args.output, "continued_baseline") / args.backbone
    with checkpoint.run_lock(destination):
        if not (destination / "last.pt").exists():
            spec = get_spec(args.backbone)
            datasets = [SoccerDataset(config, split, spec) for split in ("train", "val")]
            identity_fields = {"config": config["identity"], "source": checkpoint.source_identity(),
                               "train_val_assets": checkpoint.asset_identity(datasets), "stage": "gmr"}
            shutil.copy2(original, destination / "best.pt")
            dump_json(destination / "config.json", config)
            state.update(identity_fields, config=config, identity=fingerprint(identity_fields))
            state.pop("format", None)
            checkpoint.save(destination / "last.pt", state)
    print(train(config, destination, "gmr", args.device, resume=True))


if __name__ == "__main__":
    main()
