#!/usr/bin/env python3
"""Train and evaluate frozen GEQ with validation BCE or AUROC selection."""

import argparse
import json
from functools import partial
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path[:0] = [
    str(EXPERIMENTS / "frozen_baseline_geq_20261119"),
    str(EXPERIMENTS / "geq_operating_points_20261119"),
]

import baseline
import stage2 as stage
import testing
from archive import ARCHIVE, RELEASE_METHODS
from metrics import aligned_predictions, fit, localization_scores, score
import numpy as np
from sklearn.metrics import roc_auc_score
from soccergmr.io import dump_json, dump_jsonl, fingerprint, read_json, read_jsonl, sha256
from soccergmr.predict import export
from torch.nn import functional as F
import torch

VARIANTS = {"baseline": "baseline", "dmma": "e9"}
CRITERIA = {"bce": "val_bce", "auroc": "val_auroc_exact"}
OUTPUT = HERE / "outputs"


def prepare(args):
    records = read_json(ARCHIVE / "manifest.json")["checkpoints"].values()
    for variant, native in VARIANTS.items():
        sources = {}
        for record in records:
            if record["method"] == RELEASE_METHODS[native]:
                path = ARCHIVE / record["path"]
                if sha256(path) != record["sha256"]:
                    raise ValueError(f"Checkpoint hash mismatch: {path}")
                sources[record["backbone"]] = {
                    **record, "path": str(path), "filename": path.name, "method": native,
                }
        if set(sources) != set(stage.BACKBONES):
            raise ValueError(f"Expected all source checkpoints for {variant}")
        stage.prepare(argparse.Namespace(data_root=args.data_root, output=OUTPUT / variant / "dual"),
                      checkpoints=sources)
        inputs = read_json(OUTPUT / variant / "dual" / "inputs.json")
        for criterion in CRITERIA:
            dump_json(OUTPUT / variant / criterion / "inputs.json", inputs)


@stage.torch.no_grad()
def validate(model, dataset, config, device):
    model.eval()
    predictions, logits, labels = [], [], []
    variant = config["_method"]
    exporter = baseline.get_exporter(config) if variant == "baseline" else export
    for metas, inputs, targets in stage.make_loader(dataset, config["protocol"]["eval_batch_size"]):
        outputs = stage.forward(model, config["backbone"], stage.move(inputs, device), metas=metas)
        batch_logits = outputs["geq_logit"].reshape(-1)
        logits.append(batch_logits.cpu())
        labels.append(targets["exist_label"].reshape(-1).cpu())
        rows = (baseline.candidate_rows(outputs["native_output"], batch_logits, metas, exporter)
                if variant == "baseline" else exporter(outputs, metas))
        predictions.extend(rows)
    raw = stage.torch.cat(logits).to(stage.torch.float64)
    y = stage.torch.cat(labels).to(stage.torch.float64)
    if not stage.torch.isfinite(raw).all() or y.unique().numel() != 2:
        raise ValueError("Validation requires finite GEQ logits and both classes")
    probabilities = raw.sigmoid().numpy()
    return predictions, {
        "val_bce": float(F.binary_cross_entropy_with_logits(raw, y)),
        "val_auroc_exact": 100 * float(roc_auc_score(y.numpy(), raw.numpy())),
        "val_score_median": float(np.median(probabilities)),
        "val_score_mean": float(probabilities.mean()),
        "val_score_le_005_fraction": float((probabilities <= 0.05).mean()),
    }


def train_dual(args, config, spec):
    directory = args.output / "runs" / spec.name
    protocol = config["protocol"]
    patience = 20
    training = stage.get_dataset(config, spec, "stage2_train")
    validation = stage.get_dataset(config, spec, "val")
    stage.ck.seed_all(protocol["seed"])
    with stage.ck.run_lock(directory):
        model, source = stage.initialize(args, config, spec)
        base_digest = stage.state_digest(model.base)
        is_baseline = source["method"] == "baseline"
        base_key = "baseline" if is_baseline else "dmma"
        mode = f"frozen_{base_key}_geq"
        hashes = {f"{base_key}_sha256": source["sha256"],
                  f"{base_key}_state_sha256": base_digest}
        identity_fields = {
            "source": source["sha256"], "config": config,
            "code": stage.ck.source_identity(), "runner": sha256(__file__),
            "entry": sha256(Path(stage.__file__)),
            "train": sha256(training.path), "val": sha256(validation.path),
            "metrics": ("val_bce", "val_auroc_exact"), "patience": patience,
        }
        identity = stage.fingerprint(identity_fields)
        last_path = directory / "last.pt"
        best_paths = {key: directory / f"best_{key}.pt" for key in CRITERIA}
        complete_path = directory / "complete.json"
        config_path = directory / "config.json"
        if complete_path.exists():
            complete = read_json(complete_path)
            saved_config = read_json(config_path)
            if (saved_config["config"] != config or saved_config["source"]["sha256"] != source["sha256"]
                    or complete[f"{base_key}_sha256"] != source["sha256"]):
                raise ValueError(f"Completed dual-selection run has a different identity: {directory}")
            for criterion in CRITERIA:
                selected = stage.ck.load(best_paths[criterion], identity=complete["identity"], stage=mode)
                if (sha256(best_paths[criterion]) != complete["best"][criterion]["sha256"]
                        or selected[f"{base_key}_sha256"] != source["sha256"]
                        or selected["epoch"] != complete["best"][criterion]["epoch"]):
                    raise ValueError(f"Selected checkpoint hash mismatch: {best_paths[criterion]}")
            return

        optimizer = torch.optim.AdamW(model.geq.parameters(),
                                      lr=protocol["geq_lr_head"],
                                      weight_decay=protocol["weight_decay"])
        generator = torch.Generator().manual_seed(protocol["seed"])
        loader = stage.make_loader(training, protocol["batch_size"], generator)
        selectors = {
            "bce": stage.Selector("Val BCE (logits)", patience=patience, mode="min"),
            "auroc": stage.Selector("Val AUROC (%)", patience=patience, mode="max"),
        }
        history = []
        best_geq = {key: None for key in CRITERIA}
        if last_path.exists():
            prior = stage.ck.load(last_path, stage=mode)
            if prior["identity"] != identity:
                saved_config = read_json(config_path)
                if (saved_config["config"] != config
                        or prior[f"{base_key}_sha256"] != source["sha256"]
                        or prior[f"{base_key}_state_sha256"] != base_digest
                        or set(prior["selectors"]) != set(CRITERIA)
                        or not prior["history"]
                        or any(not {"val_bce", "val_auroc_exact"}.issubset(row) for row in prior["history"])):
                    raise ValueError(f"Dual-selection resume identity mismatch: {directory}")
                identity = prior["identity"]
            model.geq.load_state_dict(prior["geq"], strict=True)
            optimizer.load_state_dict(prior["optimizer"])
            selectors = {key: stage.Selector.from_state(value)
                         for key, value in prior["selectors"].items()}
            history, best_geq = prior["history"], prior["best_geq"]
            stage.ck.restore_rng(prior["rng"], generator)

        dump_json(directory / "config.json", {
            "config": config, "source": source, **hashes,
            "training_queries": len(training), "validation_queries": len(validation),
            "max_epochs": protocol["geq_max_epochs"], "patience_each_metric": patience,
            "selection_metrics": {key: selector.metric for key, selector in selectors.items()},
            f"{base_key}_parameters": sum(p.numel() for p in model.base.parameters()),
            "trainable_geq_parameters": sum(p.numel() for p in model.geq.parameters()),
        })
        print(f"TRAIN {spec.name} with BCE + AUROC tracking, {len(training)} train / "
              f"{len(validation)} val", flush=True)
        for epoch in range(len(history) + 1, protocol["geq_max_epochs"] + 1):
            if all(selector.stale >= patience for selector in selectors.values()):
                break
            started = time.monotonic()
            model.train()
            if any(module.training for module in model.base.modules()):
                raise RuntimeError("Frozen localization backbone entered training mode")
            losses = []
            for index, batch in enumerate(loader):
                loss = stage.step(model, spec.name, batch, optimizer,
                                  protocol["gradient_clip"], check_gradients=index == 0)
                losses.append(loss)
            if stage.state_digest(model.base) != base_digest:
                raise RuntimeError(f"Frozen {base_key} changed during epoch {epoch}")

            predictions, metrics = validate(model, validation, config, stage.DEVICE)
            auc_value, oracle, gap = stage.compute_orc_gap(predictions, validation.data)
            row = {
                "epoch": epoch, "loss": float(torch.stack(losses).mean()),
                "val_auroc": metrics["val_auroc_exact"],
                "val_auroc_exact": metrics["val_auroc_exact"],
                "val_bce": metrics["val_bce"],
                "val_gmiou_1_auc": auc_value, "val_gmiou_1_oracle": oracle,
                "val_orc_gap": gap, "val_score_median": metrics["val_score_median"],
                "val_score_mean": metrics["val_score_mean"],
                "val_score_le_005_fraction": metrics["val_score_le_005_fraction"],
                "seconds": round(time.monotonic() - started, 2),
            }
            current_weights = {name: value.detach().cpu().clone()
                               for name, value in model.geq.state_dict().items()}
            for key, metric in CRITERIA.items():
                decision = selectors[key].update(epoch, row[metric])
                if decision["improved"]:
                    best_geq[key] = current_weights
                row[f"{key}_improved"] = decision["improved"]
                row[f"{key}_stale"] = decision["stale"]
                row[f"{key}_best_epoch"] = decision["best_epoch"]
            history.append(row)
            stage.ck.save(last_path, {
                "identity": identity, "stage": mode, "epoch": epoch,
                "geq": model.geq.state_dict(), "best_geq": best_geq,
                "optimizer": optimizer.state_dict(),
                "selectors": {key: selector.state_dict() for key, selector in selectors.items()},
                "history": history, "rng": stage.ck.rng_state(generator), **hashes,
            })
            print(json.dumps(row), flush=True)

        last = stage.ck.load(last_path, identity=identity, stage=mode)
        best = {}
        for key, selector in selectors.items():
            selected_epoch = selector.best_epoch
            if selected_epoch < 1 or last["best_geq"][key] is None:
                raise RuntimeError(f"No checkpoint was selected for {key}")
            stage.ck.save(best_paths[key], {
                "identity": identity, "stage": mode, "epoch": selected_epoch,
                "selection_metric": selector.metric, "selection_value": selector.best,
                "geq": last["best_geq"][key], **hashes,
            })
            best[key] = {
                "epoch": selected_epoch, "metric": selector.metric, "value": selector.best,
                "sha256": sha256(best_paths[key]),
            }
        dump_json(directory / "history.json", history)
        dump_json(complete_path, {
            "identity": identity, "status": "complete", "completed_epoch": len(history),
            "stopped_when_both_stale": all(s.stale >= patience for s in selectors.values()),
            "test_used_for_selection": False, "best": best, **hashes,
        })
        print(f"DONE training {spec.name}: BCE epoch {best['bce']['epoch']}, "
              f"AUROC epoch {best['auroc']['epoch']}, completed {len(history)} epochs", flush=True)


def publish_selected_checkpoint(args, criterion, backbone):
    source_dir = OUTPUT / args.variant / "dual" / "runs" / backbone
    selection = "auroc" if criterion == "auroc_current" else criterion
    complete_path = source_dir / "complete.json"
    training_active = not complete_path.exists()
    if training_active and criterion != "auroc_current":
        raise FileNotFoundError(f"Training has not completed: {complete_path}")
    target_dir = OUTPUT / args.variant / criterion / "runs" / backbone
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "best.pt"
    if target.exists():
        target.unlink()
    mode = f"frozen_{'baseline' if args.variant == 'baseline' else 'dmma'}_geq"
    if training_active:
        last = stage.ck.load(source_dir / "last.pt", stage=mode)
        selector = last["selectors"][selection]
        selected_epoch = selector["best_epoch"]
        checkpoint = {
            "identity": last["identity"], "stage": mode, "epoch": selected_epoch,
            "selection_metric": selector["metric"], "selection_value": selector["best"],
            "geq": last["best_geq"][selection],
            **{key: value for key, value in last.items() if key.endswith("_sha256")},
        }
        stage.ck.save(target, checkpoint)
        completed_epoch = last["epoch"]
        identity = last["identity"]
        hashes = {key: value for key, value in last.items() if key.endswith("_sha256")}
    else:
        metadata = read_json(complete_path)
        selected = metadata["best"][selection]
        source = source_dir / f"best_{selection}.pt"
        if sha256(source) != selected["sha256"]:
            raise ValueError(f"Selected checkpoint hash mismatch: {source}")
        target.hardlink_to(source)
        selected_epoch = selected["epoch"]
        completed_epoch = metadata["completed_epoch"]
        identity = metadata["identity"]
        hashes = {key: value for key, value in metadata.items() if key.endswith("_sha256")}
    dump_json(target_dir / "complete.json", {
        "identity": identity, "status": "complete", "best_epoch": selected_epoch,
        "completed_epoch": completed_epoch, "best_sha256": sha256(target),
        "test_used_for_selection": False, "snapshot_training_active": training_active,
        **hashes,
    })


@stage.torch.no_grad()
def evaluate_operating_points(args, config, spec, compare):
    path = args.output / "predictions" / spec.name
    selected = read_json(args.output / "runs" / spec.name / "complete.json")
    inputs = read_json(args.output / "inputs.json")
    stage.ck.seed_all(config["protocol"]["seed"])
    model, source, _ = stage.load_selected(args, config, spec)
    validation = stage.get_dataset(config, spec, "val")
    if sha256(validation.path) != inputs["datasets"]["val"]["sha256"]:
        raise ValueError("Validation labels changed")
    paired_validation = {args.variant: [], "frozen_geq": []}
    for metas, batch, _ in stage.make_loader(validation, config["protocol"]["eval_batch_size"]):
        _, control, tuned = compare(model, spec.name, metas, stage.move(batch, stage.DEVICE), "val")
        paired_validation[args.variant].extend(control)
        paired_validation["frozen_geq"].extend(tuned)
    fitted = {}
    for method, rows in paired_validation.items():
        dump_jsonl(path / "val" / f"{method}.jsonl", rows)
        _, probabilities, labels = aligned_predictions(rows, validation.data)
        fitted[method] = fit(probabilities, labels)

    result = []
    for split in stage.SPLITS:
        entry = inputs["datasets"][split]
        metadata = read_json(path / split / "metrics.json")
        if (not metadata["exact_localization_parity"]
                or metadata[f"{args.variant}_sha256"] != source["sha256"]
                or metadata["geq_sha256"] != selected["best_sha256"]
                or metadata["labels_sha256"] != entry["sha256"]
                or sha256(entry["path"]) != entry["sha256"]):
            raise ValueError(f"Prediction provenance differs for {spec.name}/{split}")
        truth = read_jsonl(entry["path"])
        for method, working_points in fitted.items():
            predictions = read_jsonl(path / split / f"{method}.jsonl")
            aligned, probabilities, labels = aligned_predictions(predictions, truth)
            result.append({
                "variant": args.variant, "criterion": args.criterion, "backbone": spec.name,
                "split": split, "method": method,
                "test_score_median": float(np.median(probabilities)),
                **score(working_points, probabilities, labels, localization_scores(aligned, truth)),
            })
    dump_json(args.output / "operating_points" / f"{spec.name}.json", {
        "checkpoint": selected, "validation_labels_sha256": inputs["datasets"]["val"]["sha256"],
        "fitted": {method: points.record() for method, points in fitted.items()},
        "results": result,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "test", "benchmark"))
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--criterion", choices=(*CRITERIA, "dual", "auroc_current"))
    parser.add_argument("--backbone", choices=stage.BACKBONES)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    args.data_root = args.data_root.resolve()
    stage.torch.set_num_threads(2)
    if args.action == "prepare":
        prepare(args)
        return
    if not all((args.variant, args.criterion, args.backbone)):
        parser.error("--variant, --criterion and --backbone are required")
    args.output = OUTPUT / args.variant / args.criterion
    config = stage.get_config(args.backbone, args.data_root, VARIANTS[args.variant])
    spec = stage.get_spec(args.backbone)
    compare = testing.paired_forward
    if args.variant == "baseline":
        compare = partial(baseline.paired_forward, exporter=baseline.get_exporter(config))
    if args.action == "train":
        if args.criterion != "dual":
            parser.error("Training requires --criterion dual")
        args.output = OUTPUT / args.variant / "dual"
        train_dual(args, config, spec)
    elif args.action == "test":
        if args.criterion == "dual":
            parser.error("Tests require --criterion bce or auroc")
        publish_selected_checkpoint(args, args.criterion, args.backbone)
        testing.test(args, config, spec, compare=compare, base_key=args.variant)
        evaluate_operating_points(args, config, spec, compare)
    else:
        testing.benchmark(args, config, spec, base_key=args.variant)


if __name__ == "__main__":
    main()
