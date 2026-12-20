"""Single-GPU three-stage latency & parameter profiler (Table S6).

Measures Baseline -> +DMMA -> UniGMR (with GEQ + local-global fusion) over
120 equidistant Soccer-GMR Full-Decodable queries at batch size 1 after 20
CUDA-synchronized warm-up queries, using process-isolated workers per backbone.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

from .. import checkpoint as ck
from ..backbones.registry import forward, get_spec
from ..config import configure_data
from ..data import SoccerDataset, collate, move
from ..io import dump_json, read_json, sha256, write_csv
from ..modules.fusion import apply_fusion, load_fusion_params
from ..paths import (
    BACKBONE_DISPLAY_NAMES,
    BACKBONES,
    checkpoint_path as resolve_checkpoint_path,
    ensure_output_dir,
)

LATENCY_BACKBONES: tuple[str, ...] = ("moment_detr", "cg_detr", "sim_detr", "bam_detr")


def benchmark_backbone_mode(
    backbone: str,
    mode: str,
    device: str = "cuda:0",
    n_queries: int = 120,
    warmup: int = 20,
) -> dict[str, Any]:
    """Profile one `(backbone, mode)` (`baseline`, `dmma`, or `unigmr`) on Full-Decodable."""
    torch.set_num_threads(2)
    base_method = "baseline" if mode == "baseline" else "dmma"
    base_ckpt = resolve_checkpoint_path(backbone, base_method, must_exist=True)
    geq_ckpt = resolve_checkpoint_path(backbone, "dmma_geq", must_exist=True) if mode == "unigmr" else None
    fusion = load_fusion_params(backbone) if mode == "unigmr" else None

    model, config = ck.load_trained_model(
        backbone=backbone,
        checkpoint_path=base_ckpt,
        geq_checkpoint_path=geq_ckpt,
        experiment=base_method,
        device=device,
        split="test_full",
    )
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    cached_inputs = []
    try:
        configure_data(config, split="test_full")
        dataset = SoccerDataset(config, "test_full", get_spec(backbone))

        indices = np.linspace(0, len(dataset) - 1, min(n_queries, len(dataset)), dtype=int)
        for idx in indices:
            metas, batch, _ = collate([dataset[int(idx)]])
            cached_inputs.append((metas, move(batch, device)))

        def _run_one(metas, batch):
            out = forward(model, backbone, batch, metas=metas)
            if mode == "unigmr":
                native = out["native_output"]
                dmma_p = float(native.get("pred_exist_logits", native.get("pred_exist_logit")).reshape(-1).sigmoid().item())
                geq_p = float(out["geq_logit"].reshape(-1).sigmoid().item())
                return float(apply_fusion([dmma_p], [geq_p], fusion)[0])
            return out

        times_ms: list[float] = []
        with torch.inference_mode():
            for metas, batch in cached_inputs[: min(warmup, len(cached_inputs))]:
                _run_one(metas, batch)
            for metas, batch in cached_inputs:
                if use_cuda:
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                _run_one(metas, batch)
                if use_cuda:
                    torch.cuda.synchronize(device)
                times_ms.append(1000.0 * (time.perf_counter() - t0))

        n_params = int(sum(par.numel() for par in model.parameters()))
        rec = {
            "backbone": backbone,
            "display": BACKBONE_DISPLAY_NAMES.get(backbone, backbone),
            "mode": mode,
            "params": n_params,
            "params_M": round(n_params / 1e6, 3),
            "latency_mean_ms": round(float(mean(times_ms)), 3),
            "latency_median_ms": round(float(median(times_ms)), 3),
            "latency_p95_ms": round(float(np.percentile(times_ms, 95)), 3),
            "queries": len(times_ms),
            "warmup": warmup,
            "batch_size": 1,
            "split": "test_full",
            "gpu": torch.cuda.get_device_name(device) if use_cuda else "cpu",
            "base_sha256": sha256(base_ckpt)[:12],
            "geq_sha256": sha256(geq_ckpt)[:12] if geq_ckpt is not None else "",
        }
        return rec
    finally:
        if hasattr(model, "close"):
            model.close()
        del model, cached_inputs
        if use_cuda:
            torch.cuda.empty_cache()


def profile_latency_table(
    backbones: Sequence[str] = LATENCY_BACKBONES,
    device: str = "cuda:0",
    output_dir: str | Path | None = None,
    n_queries: int = 120,
    warmup: int = 20,
) -> dict[str, Any]:
    """Profile 3-stage latency & parameters across backbones in isolated subprocesses (Table S6)."""
    out_dir = ensure_output_dir(output_dir, "latency")
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for bb in backbones:
        part_path = parts_dir / f"{bb}.json"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "unigmr.evaluation.latency",
            "--worker-backbone",
            bb,
            "--device",
            device,
            "--queries",
            str(n_queries),
            "--warmup",
            str(warmup),
            "--output",
            str(part_path),
        ]
        subprocess.run(cmd, check=True)
        part_recs = read_json(part_path)
        all_records.extend(part_recs)
        by_mode = {r["mode"]: r for r in part_recs}
        b, d, u = by_mode["baseline"], by_mode["dmma"], by_mode["unigmr"]
        summary_rows.append(
            {
                "backbone": bb,
                "display": BACKBONE_DISPLAY_NAMES.get(bb, bb),
                "base_params_M": round(b["params"] / 1e6, 2),
                "dmma_delta_params_M": f"{(d['params'] - b['params']) / 1e6:+.2f}",
                "geq_delta_params_M": f"{(u['params'] - d['params']) / 1e6:+.2f}",
                "base_ms": round(b["latency_mean_ms"], 2),
                "dmma_ms": round(d["latency_mean_ms"], 2),
                "stage1_delta_ms": f"{d['latency_mean_ms'] - b['latency_mean_ms']:+.2f}",
                "unigmr_ms": round(u["latency_mean_ms"], 2),
                "stage2_delta_ms": f"{u['latency_mean_ms'] - d['latency_mean_ms']:+.2f}",
                "total_delta_ms": f"{u['latency_mean_ms'] - b['latency_mean_ms']:+.2f}",
            }
        )

    dump_json(out_dir / "table_s6_latency.json", {"records": all_records, "summary": summary_rows})
    write_csv(out_dir / "table_s6_latency.csv", summary_rows)
    return {"records": all_records, "summary": summary_rows, "output_dir": str(out_dir)}


def _main() -> None:
    parser = argparse.ArgumentParser(description="Single-GPU 3-stage UniGMR latency worker.")
    parser.add_argument("--worker-backbone", choices=BACKBONES, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--queries", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    recs = []
    for mode in ("baseline", "dmma", "unigmr"):
        rec = benchmark_backbone_mode(
            args.worker_backbone,
            mode=mode,
            device=args.device,
            n_queries=args.queries,
            warmup=args.warmup,
        )
        recs.append(rec)
        print(
            f"[latency] {args.worker_backbone:11s} {mode:8s}: params={rec['params_M']:6.2f}M "
            f"mean={rec['latency_mean_ms']:6.2f}ms med={rec['latency_median_ms']:6.2f}ms",
            flush=True,
        )
    dump_json(args.output, recs)


if __name__ == "__main__":
    _main()
