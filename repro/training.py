"""Launch a fresh training run with local features and a separate output directory."""

import argparse
from pathlib import Path

from common import BACKBONES, MASKS, asset, model_config, output_dir, setup_sources, sha, table_entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--method", choices=("baseline", "dmma", "baseline-geq", "dmma-geq", *(f"abc-{x}" for x in MASKS)), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run one GEQ training batch and check frozen weights")
    args = parser.parse_args()
    method = args.method
    if args.smoke and not method.endswith("-geq"):
        parser.error("--smoke is available for frozen GEQ training")
    entry = table_entry("baseline" if method == "baseline-geq" else ("baseline-original" if method == "baseline" else method.removeprefix("abc-")), args.backbone)
    setup_sources(None if method == "baseline-geq" else entry["base"])
    config = model_config(entry, "val")
    if method.startswith("abc-"):
        config["architecture"]["abc_active_modules"] = method.removeprefix("abc-")
    output = output_dir(args.output, "training") / args.backbone / method
    if method.endswith("-geq"):
        import sys
        from importlib.util import spec_from_file_location, module_from_spec
        from common import EXPERIMENTS
        from soccergmr.io import dump_json

        sys.path.insert(0, str(EXPERIMENTS / "frozen_baseline_geq_20261119"))
        spec = spec_from_file_location("geq_selection", EXPERIMENTS / "geq_selection_20261119/run.py")
        selection = module_from_spec(spec)
        spec.loader.exec_module(selection)
        selection.stage.DEVICE = args.device
        config["protocol"]["geq_max_epochs"] = 200
        output.mkdir(parents=True, exist_ok=True)
        if (output / "runs" / args.backbone).exists() and not args.resume:
            parser.error("Output already has a training run. Use --resume or a fresh --output.")
        source = asset(entry["base"])
        dump_json(output / "inputs.json", {"checkpoints": {args.backbone: {
            "path": str(source), "sha256": sha(source), "method": config["_method"],
        }}})
        stage = selection.stage
        spec = stage.get_spec(args.backbone)
        training_args = argparse.Namespace(output=output)
        if args.smoke:
            stage.torch.set_num_threads(2)
            stage.ck.seed_all(config["protocol"]["seed"])
            model, _ = stage.initialize(training_args, config, spec)
            frozen = stage.state_digest(model.base)
            initial = stage.state_digest(model.geq)
            dataset = stage.get_dataset(config, spec, "stage2_train")
            batch = next(iter(stage.make_loader(dataset, config["protocol"]["batch_size"])))
            model.train()
            optimizer = stage.torch.optim.AdamW(model.geq.parameters(), lr=config["protocol"]["geq_lr_head"])
            loss = stage.step(model, spec.name, batch, optimizer, config["protocol"]["gradient_clip"], check_gradients=True)
            if frozen != stage.state_digest(model.base) or initial == stage.state_digest(model.geq):
                raise RuntimeError("Expected to change GEQ parameters while preserving the entire localization state")
            print(f"GEQ training smoke test passed for {args.backbone}: BCE={loss.item():.6f}")
        else:
            selection.train_dual(training_args, config, spec)
    else:
        from soccergmr.train import train
        from soccergmr.io import fingerprint
        config.pop("identity", None)
        config["identity"] = fingerprint(config)
        result = train(config, output, "gmr", args.device, None, args.resume)
        print(result)


if __name__ == "__main__":
    main()
