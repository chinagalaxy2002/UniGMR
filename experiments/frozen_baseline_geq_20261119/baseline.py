#!/usr/bin/env python3
"""Run the frozen-Baseline GEQ ablation and preserve historical localization export."""

from functools import partial
from pathlib import Path

from archive import ARCHIVE, HERE, RELEASE_METHODS
import stage2 as stage
import testing
from soccergmr.io import fingerprint, read_json, sha256
from soccergmr.predict import export_baseline

BASE = "baseline"


def prepare(args):
    rows = read_json(ARCHIVE / "manifest.json")["checkpoints"].values()
    baselines = {
        row["backbone"]: {**row, "method": BASE, "filename": Path(row["path"]).name,
                          "path": str(ARCHIVE / row["path"])}
        for row in rows if row["method"] == RELEASE_METHODS[BASE]
    }
    if set(baselines) != set(stage.BACKBONES):
        raise ValueError("Expected eight archived Baseline checkpoints")
    stage.prepare(args, checkpoints=baselines)


def candidate_rows(native, logits, metas, exporter):
    # The original Sim-DETR exporter scales localization scores using its
    # native (frozen) presence score. Apply GEQ only after the native export.
    if not logits.isfinite().all():
        raise FloatingPointError("Nonfinite GEQ presence logits")
    return [
        {**row, "pred_exist_score": score}
        for row, score in zip(exporter(native, metas), logits.reshape(-1).sigmoid().tolist(), strict=True)
    ]


@stage.torch.no_grad()
def predict(model, dataset, config, device):
    model.eval()
    rows = []
    exporter = get_exporter(config)
    for metas, inputs, _ in stage.make_loader(dataset, config["protocol"]["eval_batch_size"]):
        outputs = stage.forward(model, config["backbone"], stage.move(inputs, device), metas=metas)
        rows.extend(candidate_rows(outputs["native_output"], outputs["geq_logit"], metas, exporter))
    return rows


def get_exporter(config):
    return partial(export_baseline, backbone=config["backbone"], clip_length=config["data"]["clip_seconds"],
                   threshold=config["architecture"].get("exist_gate_thd", 0.4))


@stage.torch.no_grad()
def paired_forward(model, backbone, metas, inputs, split, exporter):
    native = stage.forward(model.base, backbone, inputs, metas=metas)
    outputs = stage.forward(model, backbone, inputs, metas=metas)
    qids = [m["qid"] for m in metas]
    testing.check_localization(testing.localization_tensors(native), testing.localization_tensors(outputs), split, qids)
    before = exporter(native, metas)
    after = candidate_rows(outputs["native_output"], outputs["geq_logit"], metas, exporter)
    if any(old["pred_relevant_windows"] != new["pred_relevant_windows"] for old, new in zip(before, after, strict=True)):
        raise RuntimeError(f"Baseline export changed localization in {split} at {qids}")
    return native, before, after


def main():
    args = stage.parse_args(("prepare", "train", "smoke", "test", "benchmark"), default_output=HERE / "outputs")
    if args.action == "prepare":
        prepare(args)
        return
    config = stage.get_config(args.backbone, args.data_root, BASE)
    spec = stage.get_spec(args.backbone)
    compare = partial(paired_forward, exporter=get_exporter(config))
    if args.action == "train":
        training_source = fingerprint({"ablation": sha256(Path(__file__)), "source_variant": BASE})
        stage.train(args, config, spec, predict_fn=predict, experiment_source=training_source)
    elif args.action == "smoke":
        testing.smoke(args, config, spec, compare=compare)
    elif args.action == "test":
        testing.test(args, config, spec, compare=compare, base_key=BASE)
    else:
        testing.benchmark(args, config, spec, base_key=BASE)


if __name__ == "__main__":
    main()
