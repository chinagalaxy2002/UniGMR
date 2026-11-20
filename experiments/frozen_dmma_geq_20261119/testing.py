#!/usr/bin/env python3
"""Compare frozen GEQ with standalone DMMA and evaluate the paper metrics."""

import json
from statistics import mean, median
import time

import numpy as np
import torch

from stage2 import (
    DEVICE, PROMPTS, SPLITS, STYLES, ck, forward, get_config, get_dataset, get_spec,
    initialize, load_selected, make_loader, move, parse_args, state_digest, step,
)
from evaluate_reorganized_tables import triplet
from soccergmr.evaluation.official.metrics import (
    compute_gmr_cls, compute_mAP, compute_mR_plus, compute_temporal_iou_batch_cross,
)
from soccergmr.io import dump_json, dump_jsonl, sha256
from soccergmr.predict import export


def localization_tensors(outputs):
    return {k: outputs[k] for k in ("pred_spans", "pred_logits", "pred_quality", "iou_scores") if k in outputs}


def check_localization(control, candidate, split, qids):
    if control.keys() != candidate.keys():
        raise RuntimeError(f"Localization fields changed in {split}")
    for key in control:
        if not torch.equal(control[key], candidate[key]):
            raise RuntimeError(f"Localization output {key} changed in {split} at {qids}")


@torch.no_grad()
def paired_forward(model, backbone, metas, inputs, split):
    dmma = forward(model.base, backbone, inputs, metas=metas)
    geq = forward(model, backbone, inputs, metas=metas)
    expected = localization_tensors(dmma)
    qids = [m["qid"] for m in metas]
    check_localization(expected, localization_tensors(geq), split, qids)
    before, after = export(dmma, metas), export(geq, metas)
    for old, new in zip(before, after):
        if old["pred_relevant_windows"] != new["pred_relevant_windows"]:
            raise RuntimeError(f"Exported localization changed in {split} at {old['qid']}")
    return dmma, before, after


def smoke(args, config, spec, compare=paired_forward):
    ck.seed_all(config["protocol"]["seed"])
    model, _ = initialize(args, config, spec)
    start = state_digest(model.base)
    head_start = state_digest(model.geq)
    train_data = get_dataset(config, spec, "stage2_train")
    train_batch = next(iter(make_loader(train_data, config["protocol"]["batch_size"])))
    model.train()
    optimizer = torch.optim.AdamW(model.geq.parameters(), lr=config["protocol"]["geq_lr_head"])
    loss = step(model, spec.name, train_batch, optimizer, config["protocol"]["gradient_clip"], check_gradients=True)
    if start != state_digest(model.base) or head_start == state_digest(model.geq):
        raise RuntimeError("Smoke test expected only GEQ to change")
    model.eval()
    for split in (*SPLITS, *STYLES[1:]):
        dataset = get_dataset(config, spec, split)
        metas, inputs, _ = next(iter(make_loader(dataset, config["protocol"]["eval_batch_size"])))
        compare(model, spec.name, metas, move(inputs, DEVICE), split)
    print(f"SMOKE PASS {spec.name}: BCE={loss.item():.6f}, frozen state, gradients and localization parity confirmed",
          flush=True)


def native_export(outputs, metas):
    # Preserve continuous boundaries for Multi.AP and Pred%, as in release native inference.
    spans = outputs["pred_spans"]
    boundaries = torch.stack((spans[..., 0] - spans[..., 1] / 2, spans[..., 0] + spans[..., 1] / 2), -1)
    durations = torch.tensor([meta["duration"] for meta in metas], device=spans.device)
    boundaries = boundaries.clamp(0, 1) * durations[:, None, None]
    scores = outputs["pred_quality"].squeeze(-1) if "pred_quality" in outputs else outputs["pred_logits"].softmax(-1)[..., 0]
    if "iou_scores" in outputs:
        scores = scores * outputs["iou_scores"].squeeze(-1).sigmoid()
    rows = []
    for meta, bounds, score in zip(metas, boundaries.cpu().numpy(), scores.cpu().numpy()):
        top = np.argsort(-score, kind="stable")[:10]
        rows.append({"qid": meta["qid"], "pred_relevant_windows": [
            [float(bounds[i, 0]), float(bounds[i, 1]), float(score[i])] for i in top
        ]})
    return rows


def multitarget_scores(predictions, truth):
    multi = [row for row in truth if len(row["relevant_windows"]) >= 2]
    lookup = {row["qid"]: row for row in predictions}
    hit_count = active_count = 0
    for row in multi:
        active = [p[:2] for p in lookup[row["qid"]]["pred_relevant_windows"] if p[2] > 0.1]
        if active:
            ious, _ = compute_temporal_iou_batch_cross(np.asarray(active), np.asarray(row["relevant_windows"]))
            active_count += len(active)
            hit_count += int((ious >= 0.5).any(axis=1).sum())
    return {
        "Multi.AP": compute_mAP(predictions, multi, num_workers=1)["mAP"],
        "Pred%": 100 * hit_count / active_count if active_count else None,
        "active_predictions": active_count,
        "hit_predictions": hit_count,
        "multi_target_queries": len(multi),
    }


def retrieval_scores(predictions, truth):
    scores = {
        "mAP": compute_mAP(predictions, truth, num_workers=1)["mAP"],
        "AUROC": compute_gmr_cls(predictions, truth)["AUROC"],
        "mR+@5": compute_mR_plus(predictions, truth, k_list=(5,))["mR+@5"],
    }
    for rank in (1, 3):
        for name, value in triplet(predictions, truth, rank).items():
            scores[f"G-mIoU@{rank} {name}"] = value
    return scores


@torch.no_grad()
def test(args, config, spec, compare=paired_forward, base_key="dmma"):
    ck.seed_all(config["protocol"]["seed"])
    model, source, complete = load_selected(args, config, spec)
    directory = args.output / "predictions" / spec.name
    params = dict(total=sum(p.numel() for p in model.parameters()), geq=sum(p.numel() for p in model.geq.parameters()))
    for split in (*SPLITS, *STYLES[1:]):
        dataset = get_dataset(config, spec, split)
        control, frozen, native = [], [], []
        for metas, inputs, _ in make_loader(dataset, config["protocol"]["eval_batch_size"]):
            native_output, before, after = compare(model, spec.name, metas, move(inputs, DEVICE), split)
            control.extend(before)
            frozen.extend(after)
            if split in SPLITS:
                native.extend(native_export(native_output, metas))
        if [r["qid"] for r in frozen] != [r["qid"] for r in dataset.data]:
            raise RuntimeError(f"Prediction IDs do not match {split}")
        old, new = (retrieval_scores(rows, dataset.data) for rows in (control, frozen))
        for key in ("mAP", "mR+@5", "G-mIoU@1 oracle", "G-mIoU@3 oracle"):
            if old[key] != new[key]:
                raise RuntimeError(f"Frozen GEQ changed {key} on {split}")
        destination = directory / split
        dump_jsonl(destination / f"{base_key}.jsonl", control)
        dump_jsonl(destination / "frozen_geq.jsonl", frozen)
        if native:
            dump_jsonl(destination / "native_localization.jsonl", native)
        style = "original" if split == "test_standard" else split
        dump_json(destination / "metrics.json", {
            "backbone": spec.name, "split": split, "style": style, "queries": len(dataset),
            f"{base_key}_sha256": source["sha256"], "geq_sha256": complete["best_sha256"],
            "labels_sha256": sha256(dataset.path), "exact_localization_parity": True,
            "avg_query_tokens": mean(len(row["query"].split()) for row in dataset.data) if split != "test_full" else None,
            base_key: old, "frozen_geq": new,
            "multitarget": multitarget_scores(native, dataset.data) if native else None,
            "parameters": params,
        })
        print(f"TEST {spec.name} {split}: {len(dataset)} exact localization matches; "
              f"mAP {new['mAP']:.2f}, AUROC {old['AUROC']:.2f} -> {new['AUROC']:.2f}", flush=True)


@torch.no_grad()
def benchmark(args, config, spec, base_key="dmma"):
    model, _, _ = load_selected(args, config, spec)
    data = get_dataset(config, spec, "test_full")
    indices = np.linspace(0, len(data) - 1, 120, dtype=int)
    samples = []
    for index in indices:
        from soccergmr.data import collate
        metas, inputs, _ = collate([data[index]])
        samples.append((metas, move(inputs, DEVICE)))
    rows = {}
    for name, module in ((base_key, model.base), ("frozen_geq", model)):
        durations = []
        for index, (metas, inputs) in enumerate(samples):
            torch.cuda.synchronize()
            started = time.perf_counter()
            forward(module, spec.name, inputs, metas=metas)
            torch.cuda.synchronize()
            if index >= 20:
                durations.append((time.perf_counter() - started) * 1000)
        rows[name] = {"parameters": sum(p.numel() for p in module.parameters()),
                      "latency_ms_mean": mean(durations), "latency_ms_median": median(durations)}
    dump_json(args.output / "latency" / f"{spec.name}.json", {
        "backbone": spec.name, "gpu": torch.cuda.get_device_name(),
        "batch_size": 1, "warmup_queries": 20, "timed_queries": 100, "split": "test_full",
        "protocol": "Synchronized model forward on GPU-resident pre-extracted features",
        **rows,
    })
    print(f"BENCHMARK {spec.name} {torch.cuda.get_device_name()}: {rows}", flush=True)


if __name__ == "__main__":
    args = parse_args(("smoke", "test", "benchmark"))
    config = get_config(args.backbone, args.data_root)
    spec = get_spec(args.backbone)
    {"smoke": smoke, "test": test, "benchmark": benchmark}[args.action](args, config, spec)
