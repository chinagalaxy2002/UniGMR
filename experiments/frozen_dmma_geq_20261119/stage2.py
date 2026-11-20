#!/usr/bin/env python3
"""Train the GEQ head over an immutable localization checkpoint."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPRO = ROOT / "reproduction/drive_clean_reproduction_20261114"
PROMPTS = ROOT / "experiments/query_style_sensitivity_20261115/work"
sys.path[:0] = [str(ROOT / "src"), str(REPRO / "scripts")]

from run_fixed_inference import BACKBONES, load_config
from soccergmr import checkpoint as ck
from soccergmr.backbones.registry import build, forward, get_spec
from soccergmr.data import SoccerDataset, collate, move
from soccergmr.evaluation import compute_orc_gap
from soccergmr.evaluation.official.metrics import compute_gmr_cls
from soccergmr.geq import GEQFull
from soccergmr.io import dump_json, fingerprint, read_jsonl, sha256
from soccergmr.predict import predict
from soccergmr.selection import Selector

STYLES = ("original", "question", "noun_phrase", "keyword", "verbose")
SPLITS = ("test_standard", "test_full")
BENCHMARK_BACKBONES = ("moment_detr", "cg_detr", "sim_detr", "bam_detr")
DEVICE = "cuda:0"
PRE_ABLATION_ENTRY_SHA256 = "573aad4e78bcd0d45a6c47b530007e3e0d3bcf83d2d87f8d4de51bd0c0e59b69"
ORACLE_GAP_ENTRY_SHA256 = "f62dc7e1a12ebe4b5e0c44d5126dca97905a922f60c00f101d7af85eb751a248"
SELECTION_METRICS = {
    "val_orc_gap": ("Val Orc-gap (%)", "min"),
    "val_bce": ("Val BCE (logits)", "min"),
    "val_auroc_exact": ("Val AUROC (%)", "max"),
}


class FrozenGEQ(GEQFull):
    def __init__(self, base, spec):
        super().__init__(base, spec)
        self.base.requires_grad_(False)
        self.base.eval()

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self


def state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def inputs_manifest():
    with (REPRO / "manifests/required_checkpoints.tsv").open() as stream:
        entries = list(csv.DictReader(stream, delimiter="\t"))
    return {row["backbone"]: row for row in entries if row["method"] == "e9"}


def prepare(args, checkpoints=None):
    resolved = checkpoints
    if resolved is None:
        resolved = {}
        for backbone, row in inputs_manifest().items():
            candidates = [
                ROOT / "checkpoints" / backbone / "e9" / row["filename"],
                ROOT / "reproduction/paper_tables/native_checkpoints" / backbone / "dmma" / row["filename"],
            ]
            for path in candidates:
                if path.is_file() and path.stat().st_size == int(row["size_bytes"]) and sha256(path) == row["sha256"]:
                    resolved[backbone] = {**row, "path": str(path.resolve())}
                    break
            else:
                raise FileNotFoundError(f"No manifest-matching DMMA checkpoint for {backbone}: {candidates}")

    config = get_config("sim_detr", args.data_root)
    spec = get_spec("sim_detr")
    datasets = {}
    for split in ("stage2_train", "val", *SPLITS, *STYLES[1:]):
        dataset = get_dataset(config, spec, split)
        missing = [p for row in dataset.data for p in dataset.feature_paths(row) if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"{split}: {len(missing)} missing feature paths, e.g. {missing[:3]}")
        datasets[split] = (dataset, {Path(row["vid"]).stem for row in dataset.data})
    for split, comparisons in (("stage2_train", ("val", *SPLITS)), ("val", SPLITS)):
        for other in comparisons:
            if datasets[split][1] & datasets[other][1]:
                raise ValueError(f"Video overlap in {split} and {other}")
    identity_keys = ("qid", "vid", "duration", "relevant_windows")
    original = datasets["test_standard"][0]
    reference = {tuple(row[k] for k in identity_keys[:2]): tuple(row[k] for k in identity_keys[2:]) for row in original.data}
    for style in STYLES:
        labels = read_jsonl(PROMPTS / "labels" / style / "test.jsonl")
        expected = {tuple(row[k] for k in identity_keys[:2]): tuple(row[k] for k in identity_keys[2:]) for row in labels}
        if expected != reference or len(labels) != len(original):
            raise ValueError(f"Query-style labels for {style} differ from Standard")
    dump_json(args.output / "inputs.json", {
        "checkpoints": resolved,
        "data_root": str(args.data_root),
        "datasets": {name: {"path": str(ds.path.resolve()), "sha256": sha256(ds.path),
                            "feature_root": str(ds.feature_root.resolve()), "queries": len(ds)}
                     for name, (ds, _) in datasets.items()},
    })
    print(f"Verified {len(resolved)} pinned checkpoints and {len(datasets)} datasets", flush=True)


def get_config(backbone, data_root, method="dmma"):
    config = load_config(backbone, method, data_root)
    labels = (data_root / "labels/Standard/test.jsonl").resolve().parent
    config["data"]["splits"].update(stage2_train=str(labels / "train.jsonl"), val=str(labels / "val.jsonl"))
    return config


def get_dataset(config, spec, split):
    if split not in STYLES:
        return SoccerDataset(config, split, spec)
    data = config["data"]
    variant = {**config, "data": {
        **data,
        "splits": {**data["splits"], split: str(PROMPTS / "labels" / split / "test.jsonl")},
        "features": {**data["features"], "standard": str(PROMPTS / "features" / split)},
    }}
    return SoccerDataset(variant, split, spec)


def initialize(args, config, spec):
    manifest = json.loads((args.output / "inputs.json").read_text())
    source = manifest["checkpoints"][spec.name]
    path = Path(source["path"])
    if sha256(path) != source["sha256"]:
        raise ValueError(f"Localization checkpoint hash mismatch: {path}")
    base, _ = build(config, DEVICE)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    base.load_state_dict(saved["model"], strict=True)
    model = FrozenGEQ(base, spec).to(DEVICE)
    return model, source


def make_loader(dataset, batch_size, generator=None):
    return DataLoader(dataset, batch_size=batch_size, shuffle=generator is not None,
                      generator=generator, collate_fn=collate, num_workers=0)


def step(model, backbone, batch, optimizer, gradient_clip, check_gradients=False):
    metas, inputs, targets = batch
    optimizer.zero_grad(set_to_none=True)
    outputs = forward(model, backbone, move(inputs, DEVICE), metas=metas)
    logits = outputs["geq_logit"]
    if outputs["native_output"]["pred_spans"].requires_grad:
        raise RuntimeError("Frozen localization entered the gradient graph")
    loss = F.binary_cross_entropy_with_logits(logits, targets["exist_label"].to(DEVICE))
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite GEQ presence loss")
    loss.backward()
    if check_gradients:
        if any(p.grad is not None for p in model.base.parameters()):
            raise RuntimeError("Frozen localization parameters received gradients")
        if not all(p.grad is not None for p in model.geq.parameters()):
            raise RuntimeError("Missing GEQ gradients")
    torch.nn.utils.clip_grad_norm_(model.geq.parameters(), gradient_clip, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach()


def train(args, config, spec, predict_fn=predict, experiment_source=None,
          selection_metric="val_orc_gap", validation_fn=None):
    directory = args.output / "runs" / spec.name
    p = config["protocol"]
    maximum, patience = p["geq_max_epochs"], 20  # Same as the release GEQ training entry point.
    if p["accumulation"] != 1:
        raise ValueError("Expected the release GEQ batch/accumulation protocol")
    selection_label, selection_mode = SELECTION_METRICS[selection_metric]
    legacy_selection = selection_metric == "val_orc_gap" and validation_fn is None
    if not legacy_selection and validation_fn is None:
        raise ValueError("The selection metric requires a validation function")
    training = get_dataset(config, spec, "stage2_train")
    validation = get_dataset(config, spec, "val")
    ck.seed_all(p["seed"])
    with ck.run_lock(directory):
        model, source = initialize(args, config, spec)
        digest = state_digest(model.base)
        is_baseline = source["method"] == "baseline"
        base_key = "baseline" if is_baseline else "dmma"
        source_label = "Baseline" if is_baseline else "DMMA"
        hashes = {f"{base_key}_sha256": source["sha256"], f"{base_key}_state_sha256": digest}
        identity_fields = {"dmma": source["sha256"], "config": config, "source": ck.source_identity(),
                           "entry": sha256(Path(__file__)), "train": sha256(training.path),
                           "val": sha256(validation.path)}
        if experiment_source is not None:
            identity_fields["experiment_source"] = experiment_source
        if not legacy_selection:
            identity_fields["selection_metric"] = selection_metric
        identity = fingerprint(identity_fields)
        mode = "frozen_baseline_geq" if is_baseline else "frozen_dmma_geq"
        complete_path = directory / "complete.json"
        last_path = directory / "last.pt"
        prior = ck.load(last_path, stage=mode) if last_path.exists() else None
        if prior and legacy_selection:
            old_entries = [ORACLE_GAP_ENTRY_SHA256]
            if not is_baseline:
                old_entries.append(PRE_ABLATION_ENTRY_SHA256)
            for entry in old_entries:
                old_identity = fingerprint({**identity_fields, "entry": entry})
                if prior["identity"] == old_identity:
                    identity = old_identity
                    break
        if complete_path.exists():
            complete = json.loads(complete_path.read_text())
            if complete["identity"] != identity or complete["best_sha256"] != sha256(directory / "best.pt"):
                raise ValueError(f"Completed training identity mismatch: {directory}")
            print(f"Training already complete for {spec.name}", flush=True)
            return

        optimizer = torch.optim.AdamW(model.geq.parameters(), lr=p["geq_lr_head"], weight_decay=p["weight_decay"])
        generator = torch.Generator().manual_seed(p["seed"])
        loader = make_loader(training, p["batch_size"], generator)
        selector = Selector(selection_label, patience=patience, mode=selection_mode)
        history = []
        best_geq = None
        best_path = directory / "best.pt"
        if prior:
            last = prior
            if last["identity"] != identity:
                raise ValueError(f"Resume training identity mismatch: {directory}")
            model.geq.load_state_dict(last["geq"], strict=True)
            optimizer.load_state_dict(last["optimizer"])
            selector = Selector.from_state(last["selector"])
            history = last["history"]
            best_geq = last["best_geq"]
            ck.restore_rng(last["rng"], generator)
        dump_json(directory / "config.json", {
            "config": config, "source": source, **hashes,
            "training_queries": len(training), "validation_queries": len(validation),
            "max_epochs": maximum, "patience": patience, "selection": selector.metric,
            f"{base_key}_parameters": sum(p.numel() for p in model.base.parameters()),
            "trainable_geq_parameters": sum(p.numel() for p in model.geq.parameters()),
        })
        print(f"TRAIN {spec.name} {len(training)} train / {len(validation)} val, {source_label} {source['sha256'][:12]}", flush=True)

        for epoch in range(len(history) + 1, maximum + 1):
            if selector.stale >= patience:
                break
            started = time.monotonic()
            model.train()
            if any(module.training for module in model.base.modules()):
                raise RuntimeError(f"{source_label} must stay in eval mode during head training")
            losses = []
            for index, batch in enumerate(loader):
                loss = step(model, spec.name, batch, optimizer, p["gradient_clip"], check_gradients=index == 0)
                losses.append(loss)
                if epoch == 1 and index == 0:
                    print(f"TRAIN {spec.name} first optimizer step: loss={loss.item():.6f}", flush=True)

            if state_digest(model.base) != digest:
                raise RuntimeError(f"{source_label} parameters or buffers changed during epoch {epoch}")
            validation_metrics = {}
            if validation_fn is None:
                predictions = predict_fn(model, validation, config, DEVICE)
            else:
                predictions, validation_metrics = validation_fn(model, validation, config, DEVICE)
            auc, oracle, gap = compute_orc_gap(predictions, validation.data)
            roc = compute_gmr_cls(predictions, validation.data)["AUROC"]
            row = dict(epoch=epoch, loss=float(torch.stack(losses).mean()), val_auroc=roc,
                       val_gmiou_1_auc=auc, val_gmiou_1_oracle=oracle, val_orc_gap=gap,
                       **validation_metrics,
                       seconds=round(time.monotonic() - started, 2))
            decision = selector.update(epoch, row[selection_metric])
            row.update(improved=decision["improved"], stale=selector.stale)
            history.append(row)
            state = dict(identity=identity, stage=mode, epoch=epoch, geq=model.geq.state_dict(), val=row, **hashes)
            # Persist the selected head inside the resumable state first so either file
            # can be reconstructed if the process exits between checkpoint writes.
            if decision["improved"]:
                best_geq = {k: v.detach().cpu().clone() for k, v in model.geq.state_dict().items()}
            ck.save(last_path, {**state, "best_geq": best_geq, "optimizer": optimizer.state_dict(),
                                "selector": selector.state_dict(), "history": history, "rng": ck.rng_state(generator)})
            print(json.dumps(row), flush=True)

        best_epoch = selector.best_epoch
        # Build the published head from the authoritative resumable copy.
        last = ck.load(last_path, identity=identity, stage=mode)
        ck.save(best_path, dict(identity=identity, stage=mode, epoch=best_epoch, geq=last["best_geq"],
                                val=history[best_epoch - 1], **hashes))
        dump_json(directory / "history.json", history)
        dump_json(complete_path, dict(identity=identity, status="complete", best_epoch=best_epoch,
                                      completed_epoch=len(history), best_sha256=sha256(best_path),
                                      test_used_for_selection=False, **hashes))
        print(f"DONE training {spec.name}: epoch {best_epoch}, {selection_label} {selector.best:.8g}", flush=True)


def load_selected(args, config, spec):
    model, source = initialize(args, config, spec)
    directory = args.output / "runs" / spec.name
    complete = json.loads((directory / "complete.json").read_text())
    checkpoint = directory / "best.pt"
    if complete["best_sha256"] != sha256(checkpoint):
        raise ValueError("Selected checkpoint hash mismatch")
    base_key = "baseline" if source["method"] == "baseline" else "dmma"
    stage = f"frozen_{base_key}_geq"
    best = ck.load(checkpoint, identity=complete["identity"], stage=stage)
    if best[f"{base_key}_sha256"] != source["sha256"] or best[f"{base_key}_state_sha256"] != state_digest(model.base):
        raise ValueError("Selected head was fit over a different localization checkpoint")
    model.geq.load_state_dict(best["geq"], strict=True)
    model.eval()
    return model, source, complete


def parse_args(actions, default_output=HERE / "outputs"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=actions)
    parser.add_argument("--backbone", choices=BACKBONES)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=default_output)
    args = parser.parse_args()
    args.data_root = args.data_root.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.action != "prepare" and args.backbone is None:
        parser.error("--backbone is required for this action")
    torch.set_num_threads(2)
    return args


def main():
    args = parse_args(("prepare", "train"))
    if args.action == "prepare":
        prepare(args)
    else:
        train(args, get_config(args.backbone, args.data_root), get_spec(args.backbone))


if __name__ == "__main__":
    main()
