"""AMR (ICCV 2025) native two-stage (`pretrain` K=10 -> `distill` K=20) trainers.

Cleanly supports:
  - Stage-1 Pretrain (`pretrain`, 200 ep, pat=50): Baseline, +DMMA, 2^3 ABC masks, `-SA+QD`
  - Stage-2 Distill (`distill`, 100 ep, pat=30): hard-negative span mining on train split +
    teacher-student self-distillation (`loss_dill` + `loss_disc`) with shared DMMA
  - Stage-2 Frozen GEQ (`amr-geq` on +DMMA and `amr-base-geq` on Baseline)
  - AMR Joint FT (`stage='gmr_geq'`, Val Orc-gap selection)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .. import checkpoint as ck
from ..backbones.registry import build, forward, get_spec
from ..config import compose_config
from ..data import SoccerDataset, collate, move
from ..evaluation import evaluate
from ..evaluation.inference import export_predictions, predict
from ..io import dump_json, dump_jsonl, fingerprint, read_json, sha256
from ..modules.dmma import normalize_active_modules
from ..modules.geq import GEQFull
from ..paths import checkpoint_path as resolve_checkpoint_path, ensure_output_dir
from ..selection import Selector, score
from .ablations import patch_sa_only, patch_sa_qd
from .stage1 import extract_top1_slots, train as run_stage1_loop
from .stage2_geq import state_digest, train_stage2_geq


def _span_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1] - a[0], 0.0) + max(b[1] - b[0], 0.0) - inter
    return inter / union if union > 0 else 0.0


def set_active_weights(model: torch.nn.Module) -> torch.nn.Module:
    """Upstream AMR Stage-2 weight copy (`linear1/2 -> linear1/2_active`, `query_embed -> new_query_embed`)."""
    param_dict = dict(model.named_parameters())
    copied = 0
    for name, param in model.named_parameters():
        if "_active" in name:
            target_name = name.replace("_active", "")
            if target_name in param_dict and param_dict[target_name].shape == param.shape:
                param.data.copy_(param_dict[target_name].data)
                copied += 1
        elif name.endswith(".new_query_embed.weight"):
            target_name = name.replace(".new_query_embed.weight", ".query_embed.weight")
            if target_name in param_dict and param_dict[target_name].shape == param.shape:
                param.data.copy_(param_dict[target_name].data)
                copied += 1
    print(f"[amr-distill] Initialized {copied} active/new_query tensors from Stage-1 weights.", flush=True)
    return model


@torch.no_grad()
def mine_wrong_spans(
    teacher_model: torch.nn.Module,
    train_dataset: SoccerDataset,
    batch_size: int,
    device: str,
    iou_thresh: float = 0.3,
    top_k: int = 3,
) -> dict[str, list[list[float]]]:
    """Mine hard-negative spans strictly on the training split using the frozen Stage-1 AMR teacher."""
    teacher_model.eval()
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    gt_map = {row["qid"]: row.get("relevant_windows", []) for row in train_dataset.data}
    wrong_by_qid: dict[str, list[list[float]]] = {}
    pos_count = 0
    mined_count = 0
    for metas, inputs, _ in loader:
        outputs = forward(teacher_model, "amr", move(inputs, device), metas=metas)
        preds = export_predictions(outputs, metas)
        for row in preds:
            qid = row["qid"]
            gts = gt_map.get(qid, [])
            if not gts:
                wrong_by_qid[qid] = []
                continue
            pos_count += 1
            bad = []
            for win in row["pred_relevant_windows"]:
                st, ed = float(win[0]), float(win[1])
                if ed <= st:
                    continue
                max_iou = max(_span_iou((st, ed), (float(g[0]), float(g[1]))) for g in gts)
                if max_iou < iou_thresh:
                    bad.append([st, ed])
                    if len(bad) >= top_k:
                        break
            if bad:
                mined_count += 1
            wrong_by_qid[qid] = bad
    print(f"[amr-distill] Mined train hard-negatives: {mined_count}/{pos_count} positive queries.", flush=True)
    return wrong_by_qid


def build_batch_neg_mask(
    metas: list[dict[str, Any]],
    inputs: dict[str, Any],
    targets: dict[str, Any],
    wrong_by_qid: dict[str, list[list[float]]],
    clip_seconds: float = 2.0,
) -> torch.Tensor:
    """Build [B, T] binary hard-negative mask from mined wrong_spans with background fallback."""
    vid_mask = inputs["src_vid_mask"].bool()
    pos_mask = targets["src_pos_mask"].bool()
    bsz, seq_len = vid_mask.shape
    neg_mask = torch.zeros((bsz, seq_len), dtype=torch.float32, device=vid_mask.device)
    for i, meta in enumerate(metas):
        if targets["exist_label"][i].item() <= 0:
            continue
        valid_len = int(vid_mask[i].sum().item())
        spans = wrong_by_qid.get(meta["qid"], [])
        for st, ed in spans:
            s_idx = max(0, min(valid_len - 1, int(st // clip_seconds)))
            e_idx = max(s_idx + 1, min(valid_len, int((ed + clip_seconds - 1e-6) // clip_seconds)))
            neg_mask[i, s_idx:e_idx] = 1.0
        neg_mask[i] = neg_mask[i] * (~pos_mask[i]).float() * vid_mask[i].float()
        if neg_mask[i].sum().item() <= 0:
            neg_mask[i] = ((~pos_mask[i]) & vid_mask[i]).float()
    return neg_mask


def _build_amr_pair_configs(
    regime: str,
    mask: str | None = None,
    workers: int = 2,
    stage1_max_epochs: int = 200,
    stage1_patience: int = 50,
    stage2_max_epochs: int = 100,
    stage2_patience: int = 30,
    dill_coef: float = 0.5,
    disc_coef: float = 0.5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if mask is not None:
        norm_mask = normalize_active_modules(mask)
        exp_s1 = f"abc/{norm_mask}"
    elif regime == "baseline":
        exp_s1 = "baseline"
    else:
        exp_s1 = "dmma"

    pretrain_cfg = compose_config(
        "amr",
        experiment=exp_s1,
        split="val",
        overrides={
            "protocol": {"workers": int(workers), "max_epochs": int(stage1_max_epochs), "patience": int(stage1_patience)},
            "architecture": {"stage": "pretrain"},
        },
    )
    distill_arch: dict[str, Any] = {
        "stage": "distill",
        "dill_loss_coef": float(dill_coef),
        "disc_loss_coef": float(disc_coef),
    }
    if regime == "baseline" and mask is None:
        distill_arch["interlayer_adapter_type"] = None
        distill_arch["dmma_loss_coef"] = 0.0
    elif mask is not None:
        distill_arch["interlayer_adapter_type"] = "dmma"
        distill_arch["dmma_active_modules"] = normalize_active_modules(mask)

    distill_cfg = compose_config(
        "amr",
        experiment="amr_distill",
        split="val",
        overrides={
            "protocol": {"workers": int(workers), "max_epochs": int(stage2_max_epochs), "patience": int(stage2_patience)},
            "architecture": distill_arch,
        },
    )
    return pretrain_cfg, distill_cfg


def train_amr_pretrain(
    regime: str = "dmma",
    mask: str | None = None,
    output: str | Path | None = None,
    device: str = "cuda:0",
    workers: int = 2,
    max_epochs: int = 200,
    patience: int = 50,
    resume: bool = False,
) -> dict[str, Any]:
    """Train AMR Stage-1 Pretrain (`K=10`, 200 ep, pat=50)."""
    torch.set_num_threads(2)
    pretrain_cfg, _ = _build_amr_pair_configs(
        regime=regime, mask=mask, workers=workers, stage1_max_epochs=max_epochs, stage1_patience=patience
    )
    tag = f"abc_{normalize_active_modules(mask)}_stage1" if mask is not None else regime
    out_dir = ensure_output_dir(output, f"amr/{tag}")
    return run_stage1_loop(pretrain_cfg, out_dir, stage="gmr", device=device, resume=resume)


def train_amr_distill(
    regime: str = "dmma",
    stage1_checkpoint: str | Path | None = None,
    output: str | Path | None = None,
    device: str = "cuda:0",
    mask: str | None = None,
    sa_qd_rate: float | None = None,
    workers: int = 2,
    max_epochs: int = 100,
    patience: int = 30,
    dill_coef: float = 0.5,
    disc_coef: float = 0.5,
    resume: bool = False,
) -> dict[str, Any]:
    """Train AMR Stage-2 Distill (`K=20`, 100 ep, pat=30) from a Stage-1 Pretrain teacher."""
    torch.set_num_threads(2)
    if stage1_checkpoint is None:
        if mask is not None:
            s1_method = f"amr_pretrain_abc-{normalize_active_modules(mask)}"
        elif sa_qd_rate is not None:
            s1_method = "amr_pretrain_sa_qd"
        else:
            s1_method = f"amr_pretrain_{regime}"
        stage1_ckpt = resolve_checkpoint_path("amr", s1_method, must_exist=True)
    else:
        stage1_ckpt = Path(stage1_checkpoint).resolve()
    if not stage1_ckpt.is_file():
        raise FileNotFoundError(f"AMR Stage-1 pretrain checkpoint not found: {stage1_ckpt}")

    pretrain_cfg, distill_cfg = _build_amr_pair_configs(
        regime=regime,
        mask=mask,
        workers=workers,
        stage2_max_epochs=max_epochs,
        stage2_patience=patience,
        dill_coef=dill_coef,
        disc_coef=disc_coef,
    )

    tag = (
        "sa_qd"
        if sa_qd_rate is not None
        else (f"abc_{normalize_active_modules(mask)}" if mask is not None else regime)
    )
    out_dir = ensure_output_dir(output, f"amr_stage2/{tag}")

    spec = get_spec("amr")
    p = distill_cfg["protocol"]
    training = SoccerDataset(distill_cfg, "train", spec)
    validation = SoccerDataset(distill_cfg, "val", spec)
    if {Path(r["vid"]).stem for r in training.data} & {Path(r["vid"]).stem for r in validation.data}:
        raise ValueError("Train/Val video leakage")

    teacher_sha = sha256(stage1_ckpt)
    source_id = ck.source_identity()
    assets_id = ck.asset_identity([training, validation])
    identity = fingerprint(
        {
            "config": distill_cfg["identity"],
            "teacher_sha256": teacher_sha,
            "source": source_id,
            "assets": assets_id,
            "stage": f"amr_distill_{tag}",
            "sa_qd_rate": sa_qd_rate,
        }
    )

    with ck.run_lock(out_dir):
        best_path = out_dir / "best.pt"
        last_path = out_dir / "last.pt"
        complete_path = out_dir / "complete.json"

        ck.seed_all(int(p["seed"]))
        teacher, _ = build(pretrain_cfg, device)
        if sa_qd_rate is not None:
            patch_sa_only(teacher, "amr", freeze_sa=True)
        saved_s1 = ck.load(stage1_ckpt, allow_legacy=True)
        s1_state = ck.extract_state_dict(saved_s1, preferred_keys=("model", "state_dict"))
        teacher.load_state_dict(s1_state, strict=True)
        teacher.requires_grad_(False)
        teacher.eval()
        teacher_digest = state_digest(teacher)

        student, criterion = build(distill_cfg, device)
        missing, unexpected = student.load_state_dict(s1_state, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys loading AMR Stage-1 into distill student: {unexpected}")
        print(f"[amr-distill/{tag}] Loaded Stage-1 weights (distill-only keys={len(missing)})", flush=True)
        set_active_weights(student)
        if sa_qd_rate is not None:
            patch_sa_qd(student, "amr", qd_rate=sa_qd_rate)

        if complete_path.exists() and best_path.exists():
            completed = read_json(complete_path)
            if completed.get("identity") == identity and sha256(best_path) == completed.get("best_sha256"):
                print(f"[amr-distill/{tag}] Already complete in {out_dir}", flush=True)
                return completed

        mined_path = out_dir / "train_wrong_spans.json"
        if resume and mined_path.is_file():
            wrong_by_qid = read_json(mined_path)
        else:
            wrong_by_qid = mine_wrong_spans(teacher, training, int(p["eval_batch_size"]), device)
            dump_json(mined_path, wrong_by_qid)

        trainable = [par for par in student.parameters() if par.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable, lr=float(p["learning_rate"]), weight_decay=float(p["weight_decay"])
        )
        generator = torch.Generator().manual_seed(int(p["seed"]))
        loader = DataLoader(
            training,
            batch_size=int(p["batch_size"]),
            shuffle=True,
            generator=generator,
            collate_fn=collate,
            num_workers=int(p["workers"]),
        )
        selector = Selector("Val mAP", patience=int(p["patience"]), mode="max")
        epoch = 0
        history: list[dict[str, Any]] = []

        def payload() -> dict[str, Any]:
            return {
                "identity": identity,
                "stage": "gmr",
                "amr_stage": f"distill_{tag}",
                "abc_active_modules": normalize_active_modules(mask) if mask is not None else None,
                "backbone": "amr",
                "config": distill_cfg,
                "source": source_id,
                "train_val_assets": assets_id,
                "model": student.state_dict(),
                "optimizer": optimizer.state_dict(),
                "selector": selector.state_dict(),
                "epoch": epoch,
                "rng": ck.rng_state(generator),
                "history": history,
                "teacher_sha256": teacher_sha,
                "test_used_for_selection": False,
            }

        if resume and last_path.is_file():
            saved = ck.load(last_path, identity=identity, stage="gmr")
            student.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            selector = Selector.from_state(saved["selector"])
            epoch = int(saved["epoch"])
            history = list(saved["history"])
            ck.restore_rng(saved["rng"], generator)
        else:
            dump_json(out_dir / "config.json", distill_cfg)
            ck.save(last_path, payload())

        clip_sec = float(distill_cfg["data"].get("clip_seconds", 2.0))
        maximum = int(p["max_epochs"])
        while epoch < maximum and selector.stale < selector.patience:
            started = time.monotonic()
            student.train()
            criterion.train()
            teacher.eval()
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            batches = len(loader)
            for metas, inputs, targets in loader:
                moved_in, moved_tgt = move(inputs, device), move(targets, device)
                moved_tgt["src_neg_mask"] = build_batch_neg_mask(
                    metas, moved_in, moved_tgt, wrong_by_qid, clip_sec
                )
                with torch.no_grad():
                    teacher_out = forward(teacher, "amr", moved_in, targets=moved_tgt, metas=metas, epoch=epoch)
                outputs = forward(student, "amr", moved_in, targets=moved_tgt, metas=metas, epoch=epoch)
                outputs["pretrain_hs"] = teacher_out["hs"]
                loss, loss_dict = criterion(outputs, moved_tgt, epoch)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite AMR distill loss at ep={epoch + 1}: {loss_dict}")
                for module in student.modules():
                    if hasattr(module, "update_top1_ema"):
                        top1 = extract_top1_slots(outputs, moved_tgt)
                        if top1 is not None:
                            module.update_top1_ema(top1 % module.num_queries, epoch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, float(p["gradient_clip"]), error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                total_loss += float(loss.detach())

            if state_digest(teacher) != teacher_digest:
                raise RuntimeError("Frozen Stage-1 AMR teacher state changed during distill epoch")

            epoch += 1
            predictions = predict(student, validation, distill_cfg, device)
            metrics = evaluate(predictions, validation.data)
            value = score("gmr", metrics)
            decision = selector.update(epoch, value)
            row = {
                "stage": f"amr_distill_{tag}",
                "epoch": epoch,
                "score": round(value, 2),
                "best": round(selector.best, 2),
                "stale": selector.stale,
                "loss": round(total_loss / max(1, batches), 4),
                "seconds": round(time.monotonic() - started, 2),
            }
            history.append(
                {
                    "epoch": epoch,
                    "loss": total_loss / max(1, batches),
                    "selection_score": value,
                    "improved": decision["improved"],
                    "stale": selector.stale,
                    "metrics": metrics,
                }
            )
            state = payload()
            if decision["improved"]:
                ck.save(best_path, state)
                dump_json(out_dir / "best_val_metrics.json", metrics)
                dump_jsonl(out_dir / "best_val_predictions.jsonl", predictions)
            ck.save(last_path, state)
            dump_jsonl(out_dir / "history.jsonl", history)
            print(json.dumps(row), flush=True)

        completed = {
            "status": "complete",
            "stage": "gmr",
            "amr_stage": f"distill_{tag}",
            "regime": regime,
            "mask": mask,
            "identity": identity,
            "completed_epoch": epoch,
            "best_epoch": selector.best_epoch,
            "best_score": selector.best,
            "metric": selector.metric,
            "best_sha256": sha256(best_path),
            "teacher_sha256": teacher_sha,
            "test_used_for_selection": False,
        }
        dump_json(complete_path, completed)
        return completed


def train_amr_geq(
    variant: str = "dmma",
    stage2_checkpoint: str | Path | None = None,
    output: str | Path | None = None,
    device: str = "cuda:0",
    max_epochs: int = 200,
    patience: int = 20,
    resume: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train Stage-2 Frozen GEQ over frozen AMR Stage-2 distill Baseline or +DMMA."""
    is_baseline = variant in ("baseline", "base", "baseline-geq", "baseline_geq")
    base_key = "baseline" if is_baseline else "dmma"
    ckpt = (
        Path(stage2_checkpoint).resolve()
        if stage2_checkpoint is not None
        else resolve_checkpoint_path("amr", base_key, must_exist=True)
    )
    out_dir = ensure_output_dir(output, f"amr_stage2/{'base_geq' if is_baseline else 'geq'}")
    return train_stage2_geq(
        backbone="amr",
        variant=base_key,
        stage1_checkpoint=ckpt,
        output=out_dir,
        device=device,
        max_epochs=max_epochs,
        patience=patience,
        resume=resume,
        smoke=smoke,
    )


def train_amr_joint_ft(
    stage2_dmma_ckpt: str | Path | None = None,
    output: str | Path | None = None,
    device: str = "cuda:0",
    max_epochs: int = 200,
    patience: int = 20,
    workers: int = 0,
    resume: bool = False,
) -> dict[str, Any]:
    """Train AMR (2-Stage) Joint FT baseline (`stage='gmr_geq'`, Val Orc-gap selection)."""
    torch.set_num_threads(2)
    ckpt = (
        Path(stage2_dmma_ckpt).resolve()
        if stage2_dmma_ckpt is not None
        else resolve_checkpoint_path("amr", "dmma", must_exist=True)
    )
    cfg = compose_config(
        "amr",
        experiment="joint_ft",
        split="val",
        overrides={
            "protocol": {
                "workers": int(workers),
                "geq_max_epochs": int(max_epochs),
                "geq_patience": int(patience),
            },
            "architecture": {"stage": "distill"},
        },
    )
    out_dir = ensure_output_dir(output, "amr_stage2/joint_ft")
    return run_stage1_loop(cfg, out_dir, stage="gmr_geq", device=device, baseline=ckpt, resume=resume)


def train_amr_abc(
    mask: str,
    output_root: str | Path | None = None,
    device: str = "cuda:0",
    workers: int = 2,
    stage1_max_epochs: int = 200,
    stage1_patience: int = 50,
    stage2_max_epochs: int = 100,
    stage2_patience: int = 30,
    resume: bool = False,
) -> dict[str, Any]:
    """Train full 2-stage AMR (Pretrain -> Distill) for one DMMA ablation mask (BC, A, AC, AB)."""
    norm_mask = normalize_active_modules(mask)
    root = ensure_output_dir(output_root, "amr_stage2")
    s1_dir = root / f"abc_{norm_mask}_stage1"
    s2_dir = root / f"abc_{norm_mask}"
    s1 = train_amr_pretrain(
        regime="dmma",
        mask=norm_mask,
        output=s1_dir,
        device=device,
        workers=workers,
        max_epochs=stage1_max_epochs,
        patience=stage1_patience,
        resume=resume,
    )
    s2 = train_amr_distill(
        regime="dmma",
        stage1_checkpoint=s1_dir / "best.pt",
        output=s2_dir,
        device=device,
        mask=norm_mask,
        workers=workers,
        max_epochs=stage2_max_epochs,
        patience=stage2_patience,
        resume=resume,
    )
    return {"mask": norm_mask, "stage1": s1, "stage2": s2}


def train_amr_sa_qd(
    output_root: str | Path | None = None,
    device: str = "cuda:0",
    qd_rate: float = 0.25,
    workers: int = 2,
    stage1_max_epochs: int = 200,
    stage1_patience: int = 50,
    stage2_max_epochs: int = 100,
    stage2_patience: int = 30,
    resume: bool = False,
) -> dict[str, Any]:
    """Train full 2-stage AMR `-SA+QD` (Stage-1 pretrain -SA+QD -> Stage-2 distill -SA+QD)."""
    torch.set_num_threads(2)
    root = ensure_output_dir(output_root, "amr_stage2")
    s1_dir = root / "sa_qd_stage1"
    s2_dir = root / "sa_qd"

    pretrain_cfg, _ = _build_amr_pair_configs(
        regime="baseline",
        workers=workers,
        stage1_max_epochs=stage1_max_epochs,
        stage1_patience=stage1_patience,
    )
    spec = get_spec("amr")
    p = pretrain_cfg["protocol"]
    training = SoccerDataset(pretrain_cfg, "train", spec)
    validation = SoccerDataset(pretrain_cfg, "val", spec)

    with ck.run_lock(s1_dir):
        best_path = s1_dir / "best.pt"
        complete_path = s1_dir / "complete.json"
        if resume and complete_path.is_file() and best_path.is_file():
            s1_res = read_json(complete_path)
        else:
            ck.seed_all(int(p["seed"]))
            model, criterion = build(pretrain_cfg, device)
            patch_sa_qd(model, "amr", qd_rate=qd_rate)
            trainable = [par for par in model.parameters() if par.requires_grad]
            optimizer = torch.optim.AdamW(
                trainable, lr=float(p["learning_rate"]), weight_decay=float(p["weight_decay"])
            )
            generator = torch.Generator().manual_seed(int(p["seed"]))
            loader = DataLoader(
                training,
                batch_size=int(p["batch_size"]),
                shuffle=True,
                generator=generator,
                collate_fn=collate,
                num_workers=int(p["workers"]),
            )
            selector = Selector("Val mAP", patience=int(p["patience"]), mode="max")
            dump_json(s1_dir / "config.json", pretrain_cfg)
            epoch = 0
            while epoch < int(p["max_epochs"]) and selector.stale < selector.patience:
                model.train()
                criterion.train()
                for metas, inputs, targets in loader:
                    optimizer.zero_grad(set_to_none=True)
                    moved_in, moved_tgt = move(inputs, device), move(targets, device)
                    outputs = forward(model, "amr", moved_in, targets=moved_tgt, metas=metas, epoch=epoch)
                    loss, _ = criterion(outputs, moved_tgt, epoch)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, float(p["gradient_clip"]), error_if_nonfinite=True)
                    optimizer.step()
                epoch += 1
                preds = predict(model, validation, pretrain_cfg, device)
                val_map = score("gmr", evaluate(preds, validation.data))
                dec = selector.update(epoch, val_map)
                if dec["improved"]:
                    ck.save(
                        best_path,
                        {
                            "stage": "gmr",
                            "amr_stage": "pretrain_sa_qd",
                            "qd_rate": qd_rate,
                            "backbone": "amr",
                            "config": pretrain_cfg,
                            "epoch": epoch,
                            "model": model.state_dict(),
                            "test_used_for_selection": False,
                        },
                    )
            s1_res = {
                "status": "complete",
                "amr_stage": "pretrain_sa_qd",
                "best_epoch": selector.best_epoch,
                "best_score": selector.best,
                "best_sha256": sha256(best_path),
                "test_used_for_selection": False,
            }
            dump_json(complete_path, s1_res)

    s2_res = train_amr_distill(
        regime="baseline",
        stage1_checkpoint=s1_dir / "best.pt",
        output=s2_dir,
        device=device,
        sa_qd_rate=qd_rate,
        workers=workers,
        max_epochs=stage2_max_epochs,
        patience=stage2_patience,
        resume=resume,
    )
    return {"stage1": s1_res, "stage2": s2_res}
