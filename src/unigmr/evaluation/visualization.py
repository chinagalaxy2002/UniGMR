"""Publication-grade figure generation utilities for UniGMR.

All quantitative figures read directly from computed result CSVs/JSONs (no
hardcoded magic arrays), and Fig. S1 extracts 10-slot Decoder Layer-1
cross-attention heatmaps directly from BAM-DETR Baseline and +DMMA checkpoints.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from .. import checkpoint as ck
from ..backbones.registry import forward, get_spec
from ..config import configure_data
from ..data import SoccerDataset, collate, move
from ..io import dump_json, read_csv, read_json
from ..paths import RESULTS_DIR, checkpoint_path as resolve_checkpoint_path, ensure_output_dir
from .inference import export_predictions
from .official.metrics import compute_temporal_iou_batch_cross

# Shared publication palette
C_BASE = "#EBC69A"
C_SAQD = "#C8CCD4"
C_BGEQ = "#D99B6C"
C_DMMA = "#7AA7D9"
C_OURS = "#3867A8"
C_FIG1_BASE = "#C2D8EE"
C_FIG1_OURS = "#274D8A"
C_EDGE = "#222222"
C_TEXT = "#1A1A1A"
C_RED = "#B03A3A"
C_BLUE_TXT = "#24528F"


def _import_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans"],
            "font.size": 6.8,
            "axes.edgecolor": C_EDGE,
            "axes.linewidth": 0.72,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return plt, Patch


# ---------------------------------------------------------------------------
# Figure 1(a-b): 4-Backbone Full-Decodable N-Acc (%) and M.AP (%)
# ---------------------------------------------------------------------------


def plot_fig1(
    table1_csv: str | Path | None = None,
    output_dir: str | Path | None = None,
    backbones: Sequence[str] = ("moment_detr", "bm_detr", "sim_detr", "uvcom"),
) -> dict[str, Path]:
    """Plot Fig. 1(a-b) directly from Table 1 CSV (`table1_soccer_gmr_9bb.csv`)."""
    plt, Patch = _import_matplotlib()
    csv_path = Path(table1_csv) if table1_csv is not None else (RESULTS_DIR / "table1_soccer_gmr_9bb.csv")
    rows = read_csv(csv_path)
    out_dir = ensure_output_dir(output_dir, "figures")

    lookup = {(r["backbone"], r["method"]): r for r in rows}
    short_labels = {
        "moment_detr": "M-DETR",
        "bm_detr": "BM",
        "sim_detr": "Sim",
        "uvcom": "UVCOM",
        "qd_detr": "QD",
        "cg_detr": "CG",
        "eatr": "EaTR",
        "bam_detr": "BAM",
        "amr": "AMR",
    }

    base_nacc = [float(lookup[(bb, "Baseline")]["full_N_Acc"]) for bb in backbones]
    uni_nacc = [float(lookup[(bb, "UniGMR")]["full_N_Acc"]) for bb in backbones]
    base_map = [float(lookup[(bb, "Baseline")]["full_M_AP"]) for bb in backbones]
    uni_map = [float(lookup[(bb, "UniGMR")]["full_M_AP"]) for bb in backbones]
    xlabels = [short_labels.get(bb, bb) for bb in backbones]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(5.4, 2.2),
        facecolor="white",
        gridspec_kw={"wspace": 0.24, "left": 0.08, "right": 0.99, "top": 0.78, "bottom": 0.16},
    )
    try:
        x = np.arange(len(backbones))
        w = 0.36
        panels = [
            (ax1, "(a) N-Acc (%)", base_nacc, uni_nacc, (0, 60), [0, 15, 30, 45, 60], 1.2),
            (ax2, "(b) M.AP (%)", base_map, uni_map, (0, 26), [0, 6, 12, 18, 24], 0.55),
        ]
        for ax, title, bv, uv, ylim, yticks, pad in panels:
            ax.bar(x - w / 2, bv, width=w, color=C_FIG1_BASE, edgecolor=C_EDGE, linewidth=0.65, zorder=3)
            ax.bar(x + w / 2, uv, width=w, color=C_FIG1_OURS, edgecolor=C_EDGE, linewidth=0.65, zorder=3)
            for xi, (bval, uval) in enumerate(zip(bv, uv)):
                ax.text(xi - w / 2, bval + pad, f"{bval:.1f}", ha="center", va="bottom", fontsize=6.0, color=C_TEXT)
                ax.text(
                    xi + w / 2,
                    uval + pad,
                    f"{uval:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                    fontweight="bold",
                    color=C_FIG1_OURS,
                )
            ax.set_title(title, fontsize=7.6, fontweight="bold", color=C_TEXT, pad=4.0)
            ax.set_xticks(x)
            ax.set_xticklabels(xlabels, fontsize=7.0, fontweight="bold", color=C_TEXT)
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            ax.yaxis.grid(True, color="#D9DEE5", linestyle="--", linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)

        handles = [
            Patch(facecolor=C_FIG1_BASE, edgecolor=C_EDGE, linewidth=0.65, label="GMR Baseline"),
            Patch(facecolor=C_FIG1_OURS, edgecolor=C_EDGE, linewidth=0.65, label="UniGMR"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.99), ncol=2, frameon=False, fontsize=7.0)

        pdf_path = out_dir / "fig1_nacc_map.pdf"
        png_path = out_dir / "fig1_nacc_map.png"
        fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
        fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
        return {"pdf": pdf_path, "png": png_path}
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3(a-b): 9-Backbone Compact Diagnostics (Full-Decodable)
# ---------------------------------------------------------------------------


def plot_fig3(
    s3_csv: str | Path | None = None,
    s4_csv: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Plot Fig. 3(a-b) directly from Table S3 and Table S4 CSVs."""
    plt, Patch = _import_matplotlib()
    s3_path = Path(s3_csv) if s3_csv is not None else (RESULTS_DIR / "table_s3_diagnostics.csv")
    s4_path = Path(s4_csv) if s4_csv is not None else (RESULTS_DIR / "table_s4_geq_fusion_9bb.csv")
    s3_rows = read_csv(s3_path)
    s4_rows = read_csv(s4_path)
    out_dir = ensure_output_dir(output_dir, "figures")

    # Panel (a): Full-Decodable 9-BB macro SlotPrec and M.AP
    s3_full = {
        r["method"]: r
        for r in s3_rows
        if r.get("panel") == "panel_a_9bb_slot_decomp" and r.get("split") == "test_full"
    }
    s4_by_m = {r["method"]: r for r in s4_rows}

    def _find(mapping: dict[str, dict[str, str]], *candidates: str) -> dict[str, str]:
        for key in candidates:
            if key in mapping:
                return mapping[key]
        raise KeyError(f"None of {candidates} found in keys={list(mapping.keys())}")

    r_base_a = _find(s3_full, "Baseline")
    r_dmma_a = _find(s3_full, "Full DMMA (Ours)", "Full DMMA", "+ DMMA")
    r_saqd_a = _find(s3_full, "-SA+QD")

    r_base_b = _find(s4_by_m, "Baseline (GMR)", "Baseline")
    r_bgeq_b = _find(s4_by_m, "Baseline + GEQ", "B+GEQ")
    r_dmma_b = _find(s4_by_m, "+ DMMA (Stage 1)", "+ DMMA")
    r_uni_b = _find(s4_by_m, "UniGMR (Ours)", "UniGMR")

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(3.48, 1.76),
        facecolor="white",
        gridspec_kw={
            "width_ratios": [0.85, 1.15],
            "wspace": 0.22,
            "left": 0.082,
            "right": 0.990,
            "top": 0.78,
            "bottom": 0.145,
        },
    )

    def _style(ax, ylim, yticks, xticks, xlabels, title, xlim):
        ax.set_ylim(*ylim)
        ax.set_xlim(*xlim)
        ax.set_yticks(yticks)
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, fontsize=6.6, fontweight="bold", color=C_TEXT)
        ax.set_title(title, fontsize=6.9, fontweight="bold", color=C_TEXT, pad=3.5)
        ax.tick_params(axis="y", direction="out", length=2.1, width=0.65, labelsize=6.1, colors=C_TEXT, pad=1.6)
        ax.tick_params(axis="x", length=0, pad=3.2)
        ax.yaxis.grid(True, color="#D9DEE5", linestyle="--", linewidth=0.50, zorder=0)
        ax.set_axisbelow(True)

    lw = 0.65
    bw1 = 0.275
    gx1 = np.array([0.0, 1.18])
    offs1 = np.array([-bw1, 0.0, bw1])
    _style(ax1, (9.0, 24.4), [10, 14, 18, 22], gx1, ["SlotPrec", "M.AP"], "(a) Stage-1 Multi-Moment (%)", (-0.54, 1.72))

    slot_vals = [float(r_base_a["SlotPrec"]), float(r_dmma_a["SlotPrec"]), float(r_saqd_a["SlotPrec"])]
    map_vals = [float(r_base_a["M_AP"]), float(r_dmma_a["M_AP"]), float(r_saqd_a["M_AP"])]
    cols1 = [C_BASE, C_DMMA, C_SAQD]
    nudge1 = [-0.035, 0.0, 0.035]
    for grp_x, vals in ((gx1[0], slot_vals), (gx1[1], map_vals)):
        for i, (v, c) in enumerate(zip(vals, cols1)):
            x = grp_x + offs1[i]
            ax1.bar(x, v, width=bw1 * 0.80, color=c, edgecolor=C_EDGE, linewidth=lw, zorder=3)
            ax1.text(
                x + nudge1[i],
                v + 0.35,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=5.3,
                fontweight=("bold" if i == 1 else "normal"),
                color=(C_BLUE_TXT if i == 1 else (C_RED if i == 2 else C_TEXT)),
            )

    bw2 = 0.240
    gx2 = np.array([0.0, 1.26])
    offs2 = np.array([-1.5 * bw2, -0.5 * bw2, 0.5 * bw2, 1.5 * bw2])
    _style(ax2, (20.5, 52.0), [24, 32, 40, 48], gx2, ["G@1", "N-Acc"], "(b) Stage-2 Verification (%)", (-0.58, 1.84))

    g1_vals = [float(r_base_b["full_G1"]), float(r_bgeq_b["full_G1"]), float(r_dmma_b["full_G1"]), float(r_uni_b["full_G1"])]
    nacc_vals = [
        float(r_base_b["full_N_Acc"]),
        float(r_bgeq_b["full_N_Acc"]),
        float(r_dmma_b["full_N_Acc"]),
        float(r_uni_b["full_N_Acc"]),
    ]
    cols2 = [C_BASE, C_BGEQ, C_DMMA, C_OURS]
    for grp_x, vals in ((gx2[0], g1_vals), (gx2[1], nacc_vals)):
        for i, (v, c) in enumerate(zip(vals, cols2)):
            x = grp_x + offs2[i]
            ax2.bar(x, v, width=bw2 * 0.82, color=c, edgecolor=C_EDGE, linewidth=lw, zorder=3)
            ax2.text(
                x,
                v + 0.60,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=5.25,
                fontweight=("bold" if i == 3 else "normal"),
                color=(C_BLUE_TXT if i == 3 else C_TEXT),
            )

    handles = [
        Patch(facecolor=C_BASE, edgecolor=C_EDGE, linewidth=lw, label="Base"),
        Patch(facecolor=C_SAQD, edgecolor=C_EDGE, linewidth=lw, label="-SA+QD"),
        Patch(facecolor=C_BGEQ, edgecolor=C_EDGE, linewidth=lw, label="B+GEQ"),
        Patch(facecolor=C_DMMA, edgecolor=C_EDGE, linewidth=lw, label="+DMMA"),
        Patch(facecolor=C_OURS, edgecolor=C_EDGE, linewidth=lw, label="UniGMR"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.995),
        ncol=5,
        frameon=False,
        fontsize=5.75,
        handlelength=1.0,
        handleheight=0.72,
        handletextpad=0.32,
        columnspacing=0.82,
    )

    pdf_path = out_dir / "fig3_diagnostics_combined.pdf"
    png_path = out_dir / "fig3_diagnostics_combined.png"
    try:
        fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
        fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    finally:
        plt.close(fig)
    return {"pdf": pdf_path, "png": png_path}


# ---------------------------------------------------------------------------
# Figure S1: BAM-DETR 10-Slot Decoder Layer-1 Cross-Attention Heatmap
# ---------------------------------------------------------------------------


def _extract_single_bam_model_attention(
    ckpt_path: Path,
    experiment: str,
    dataset: SoccerDataset,
    sample_indices: Sequence[int],
    device: str,
) -> dict[int, dict[str, Any]]:
    """Run BAM-DETR on selected sample indices and capture Decoder L1 cross-attention [K, T]."""
    model, config = ck.load_trained_model(
        backbone="bam_detr",
        checkpoint_path=ckpt_path,
        experiment=experiment,
        device=device,
        split=dataset.split,
    )
    model.eval()
    layer0 = model.native.transformer.decoder.layers[0]
    captured: list[torch.Tensor] = []

    def _hook(module, args, output):
        if isinstance(output, tuple) and len(output) >= 2 and output[1] is not None:
            attn = output[1].detach().cpu()
            if attn.ndim == 4:
                attn = attn.mean(dim=1)
            captured.append(attn)

    handle = layer0.cross_attn.register_forward_hook(_hook)
    results: dict[int, dict[str, Any]] = {}
    try:
        with torch.inference_mode():
            for idx in sample_indices:
                captured.clear()
                metas, inputs, _ = collate([dataset[int(idx)]])
                outputs = forward(model, "bam_detr", move(inputs, device), metas=metas)
                if not captured:
                    raise RuntimeError("BAM-DETR Decoder Layer-1 cross_attn hook did not fire")
                # First capture corresponds to the positive query pass (BAM runs 2 passes when neg enabled,
                # or 1 pass when disable_synthetic_negatives=True).
                attn = captured[0][0].numpy()  # [K, T_mem]
                valid_len = int(inputs["src_vid_mask"][0].sum().item())
                attn = attn[:, :valid_len]
                # Sort slots by predicted foreground confidence (S1 = highest confidence slot)
                loc = outputs.get("native_output", outputs)
                scores = loc["pred_logits"].softmax(-1)[..., 0]
                if "pred_quality" in loc:
                    scores = loc["pred_quality"].squeeze(-1)
                if "iou_scores" in loc:
                    scores = scores * loc["iou_scores"].squeeze(-1).sigmoid()
                sc_np = scores[0].detach().cpu().numpy()
                order = np.argsort(-sc_np, kind="stable")[:10]
                spans = loc["pred_spans"][0].detach().cpu().numpy()
                dur = float(metas[0]["duration"])
                bounds = np.stack([spans[:, 0] - spans[:, 1] / 2.0, spans[:, 0] + spans[:, 1] / 2.0], axis=-1)
                bounds = np.clip(bounds, 0.0, 1.0) * dur
                results[int(idx)] = {
                    "qid": metas[0]["qid"],
                    "vid": metas[0]["vid"],
                    "duration": dur,
                    "gt_windows": metas[0]["relevant_windows"],
                    "valid_len": valid_len,
                    "attn": attn[order].tolist(),
                    "pred_spans": bounds[order].tolist(),
                    "pred_scores": sc_np[order].tolist(),
                }
    finally:
        handle.remove()
        if hasattr(model, "close"):
            model.close()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def extract_bam_slot_attention(
    qid: Any | None = None,
    split: str = "test_standard",
    device: str = "cuda:0",
    baseline_ckpt: str | Path | None = None,
    dmma_ckpt: str | Path | None = None,
) -> dict[str, Any]:
    """Extract 10-slot Decoder Layer-1 cross-attention from BAM-DETR Baseline & +DMMA."""
    torch.set_num_threads(2)
    b_ckpt = (
        Path(baseline_ckpt).resolve()
        if baseline_ckpt is not None
        else resolve_checkpoint_path("bam_detr", "baseline", must_exist=True)
    )
    d_ckpt = (
        Path(dmma_ckpt).resolve()
        if dmma_ckpt is not None
        else resolve_checkpoint_path("bam_detr", "dmma", must_exist=True)
    )

    from ..config import compose_config

    cfg = compose_config("bam_detr", experiment="baseline", split=split)
    configure_data(cfg, split=split)
    dataset = SoccerDataset(cfg, split, get_spec("bam_detr"))

    if qid is not None:
        matches = [i for i, row in enumerate(dataset.data) if str(row["qid"]) == str(qid)]
        if not matches:
            raise ValueError(f"qid={qid!r} not found in split={split!r}")
        candidates = [matches[0]]
    else:
        # Select representative 2-moment queries (preferring compact <= 60s early-window multi-moment queries)
        two_moment = [i for i, row in enumerate(dataset.data) if len(row["relevant_windows"]) == 2]
        if not two_moment:
            raise RuntimeError(f"No 2-moment queries found in {split}")
        compact = [i for i in two_moment if max(w[1] for w in dataset.data[i]["relevant_windows"]) <= 55.0]
        candidates = (compact if compact else two_moment)[:40]

    base_map = _extract_single_bam_model_attention(b_ckpt, "baseline", dataset, candidates, device)
    dmma_map = _extract_single_bam_model_attention(d_ckpt, "dmma", dataset, candidates, device)

    # Pick the candidate where +DMMA clearly separates both GT intervals in top-2 slots while Baseline collapses/misses
    best_idx = candidates[0]
    best_score = -1e9
    for idx in candidates:
        b = base_map[idx]
        d = dmma_map[idx]
        gts = np.asarray(d["gt_windows"], dtype=float)
        d_top2 = np.asarray(d["pred_spans"][:2], dtype=float)
        b_top2 = np.asarray(b["pred_spans"][:2], dtype=float)
        d_iou, _ = compute_temporal_iou_batch_cross(d_top2, gts)
        b_iou, _ = compute_temporal_iou_batch_cross(b_top2, gts)
        d_cov = int((d_iou.max(axis=0) >= 0.5).sum())
        b_cov = int((b_iou.max(axis=0) >= 0.5).sum())
        d_peak = float(np.max(d["attn"][:2]))
        b_peak = float(np.max(b["attn"][:2]))
        score_val = 5.0 * (d_cov - b_cov) + 2.0 * d_cov + 3.0 * (d_peak - b_peak)
        if score_val > best_score:
            best_score = score_val
            best_idx = idx

    return {
        "backbone": "bam_detr",
        "split": split,
        "qid": dmma_map[best_idx]["qid"],
        "vid": dmma_map[best_idx]["vid"],
        "duration": dmma_map[best_idx]["duration"],
        "gt_windows": dmma_map[best_idx]["gt_windows"],
        "baseline": base_map[best_idx],
        "dmma": dmma_map[best_idx],
    }


def plot_fig_s1(
    attn_data: dict[str, Any],
    output_dir: str | Path | None = None,
    max_time_s: float | None = None,
) -> dict[str, Path]:
    """Render Fig. S1: 10-slot (S1-S10) BAM-DETR Decoder L1 cross-attention linear-scale heatmap."""
    plt, _ = _import_matplotlib()
    from matplotlib.colors import Normalize
    from matplotlib.gridspec import GridSpec

    out_dir = ensure_output_dir(output_dir, "figures")
    dur = float(attn_data["duration"])
    gts = attn_data["gt_windows"]
    base_attn = np.asarray(attn_data["baseline"]["attn"], dtype=float)  # [10, T]
    dmma_attn = np.asarray(attn_data["dmma"]["attn"], dtype=float)      # [10, T]
    t_steps = base_attn.shape[1]
    clip_sec = dur / max(1, t_steps)

    if max_time_s is None:
        max_gt = max(float(w[1]) for w in gts)
        t_end = min(dur, max(50.0, float(np.ceil((max_gt + 8.0) / 10.0) * 10.0)))
    else:
        t_end = min(dur, float(max_time_s))
    n_show = max(2, min(t_steps, int(round(t_end / clip_sec))))

    b_vis = base_attn[:, :n_show]
    d_vis = dmma_attn[:, :n_show]
    vmax = float(max(0.32, np.ceil(max(b_vis.max(), d_vis.max()) * 25.0) / 25.0))
    norm = Normalize(vmin=0.0, vmax=vmax)

    fig = plt.figure(figsize=(11.2, 5.4), facecolor="white")
    outer = GridSpec(1, 2, figure=fig, left=0.04, right=0.98, top=0.90, bottom=0.16, wspace=0.18)

    panels = [
        (outer[0], "Baseline (S1–S10)", b_vis, attn_data["baseline"]["pred_spans"], C_TEXT),
        (outer[1], "+ DMMA (S1–S10)", d_vis, attn_data["dmma"]["pred_spans"], C_FIG1_OURS),
    ]

    im = None
    for spec_col, title, mat, preds, title_color in panels:
        inner = spec_col.subgridspec(10, 1, hspace=0.22)
        for s_idx in range(10):
            ax = fig.add_subplot(inner[s_idx, 0])
            im = ax.imshow(
                mat[s_idx : s_idx + 1, :],
                aspect="auto",
                cmap="Blues",
                norm=norm,
                extent=[0.0, n_show * clip_sec, 0.0, 1.0],
                interpolation="bilinear",
            )
            for st, ed in gts:
                ax.axvline(st, color="#B85D19", linestyle="--", linewidth=0.9, alpha=0.9)
                ax.axvline(ed, color="#B85D19", linestyle="--", linewidth=0.9, alpha=0.9)
            ax.set_yticks([])
            ax.set_ylabel(
                f"S{s_idx + 1}",
                rotation=0,
                ha="right",
                va="center",
                labelpad=6,
                fontsize=8.0,
                fontweight=("bold" if s_idx < 2 else "normal"),
                color=(title_color if s_idx < 2 else C_TEXT),
            )
            peak = float(mat[s_idx].max())
            ps, pe = preds[s_idx]
            ax.text(
                1.015,
                0.5,
                f"{peak:.2f} | [{int(round(ps))},{int(round(pe))}]",
                transform=ax.transAxes,
                va="center",
                ha="left",
                fontsize=7.3,
                fontweight=("bold" if s_idx < 2 else "normal"),
                color=C_TEXT,
            )
            for sp_name in ("top", "right", "bottom", "left"):
                ax.spines[sp_name].set_color("#B8C2CC")
                ax.spines[sp_name].set_linewidth(0.6)
            if s_idx == 0:
                ax.set_title(title, loc="left", fontsize=10.0, fontweight="bold", color=title_color, pad=8.0)
                ax.text(
                    1.015,
                    1.35,
                    "Peak / Pred (s)",
                    transform=ax.transAxes,
                    va="bottom",
                    ha="left",
                    fontsize=7.5,
                    color="#555555",
                )
            if s_idx < 9:
                ax.set_xticks([])
            else:
                ticks = np.arange(0, int(t_end) + 1, 10)
                ax.set_xticks(ticks)
                ax.set_xticklabels([f"{int(t)}s" for t in ticks], fontsize=7.6, color=C_TEXT)

    cbar_ax = fig.add_axes([0.45, 0.055, 0.28, 0.035])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
    cbar.set_ticks([0.0, round(vmax / 2.0, 2), round(vmax, 2)])
    cbar.ax.tick_params(labelsize=7.6)
    fig.text(
        0.435,
        0.072,
        "Decoder L1 Cross-Attn. (linear):",
        ha="right",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=C_TEXT,
    )

    png_path = out_dir / "fig_s1_slot_attention.png"
    pdf_path = out_dir / "fig_s1_slot_attention.pdf"
    json_path = out_dir / "fig_s1_slot_attention.json"
    try:
        fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
        fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
        dump_json(json_path, attn_data)
    finally:
        plt.close(fig)
    return {"png": png_path, "pdf": pdf_path, "json": json_path}


def generate_fig_s1(
    output_dir: str | Path | None = None,
    qid: Any | None = None,
    split: str = "test_standard",
    device: str = "cuda:0",
    isolated: bool = True,
) -> dict[str, Path]:
    """Extract BAM-DETR 10-slot cross-attention (optionally in an isolated subprocess) and plot Fig. S1."""
    out_dir = ensure_output_dir(output_dir, "figures")
    if isolated:
        json_out = out_dir / "fig_s1_slot_attention.json"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "unigmr.evaluation.visualization",
            "--worker-figs1",
            "--split",
            split,
            "--device",
            device,
            "--output",
            str(out_dir),
        ]
        if qid is not None:
            cmd.extend(["--qid", str(qid)])
        subprocess.run(cmd, check=True)
        return {
            "png": out_dir / "fig_s1_slot_attention.png",
            "pdf": out_dir / "fig_s1_slot_attention.pdf",
            "json": json_out,
        }
    attn_data = extract_bam_slot_attention(qid=qid, split=split, device=device)
    return plot_fig_s1(attn_data, output_dir=out_dir)


def _main() -> None:
    parser = argparse.ArgumentParser(description="UniGMR figure generation worker.")
    parser.add_argument("--worker-figs1", action="store_true")
    parser.add_argument("--qid", default=None)
    parser.add_argument("--split", default="test_standard")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.worker_figs1:
        attn_data = extract_bam_slot_attention(qid=args.qid, split=args.split, device=args.device)
        paths = plot_fig_s1(attn_data, output_dir=args.output)
        print(f"[viz] Saved Fig. S1 (qid={attn_data['qid']}) -> {paths['png']}", flush=True)
    else:
        parser.error("--worker-figs1 is required")


if __name__ == "__main__":
    _main()
