# UniGMR Paper Checkpoint & Reproduction Index (Final Sync)

This document maps every table and figure in the current manuscript to its exact checkpoint paths under `checkpoints/`, its configuration under `configs/`, and the live GPU reproduction command.

All **127 active checkpoints** are indexed with exact byte sizes and SHA-256 checksums in:
- [`results/checkpoints.csv`](../results/checkpoints.csv) (verified by `./reproduce.sh verify`)
- [`results/checkpoint_manifest_20261204.csv`](../results/checkpoint_manifest_20261204.csv)
- [`results/table_methods.csv`](../results/table_methods.csv) (main + $2^3$ ablation routing)
- [`results/table_ablation_extra.csv`](../results/table_ablation_extra.csv) (Appendix Tables 12 & 13 routing)

---

## 1. Checkpoint Directory Structure (`checkpoints/`)

| Directory | # Files | Covers Paper Tables | Notes |
| :--- | :---: | :--- | :--- |
| `checkpoints/baseline_original/<bb>/` | 8 | Tables 1, 3, 4, 5, 11–17 | Matched `bs=8` converged baselines (`qd`, `cg`, code-fixed `bam`, converged 200-ep `uvcom`; official `eatr` `bs=32`) |
| `checkpoints/baseline_geq_auroc/<bb>/best_head.pt` | 8 | Tables 4, 15, 17 | Frozen Stage-2 GEQ heads trained on top of each matched Baseline |
| `checkpoints/dmma_main/<bb>/best.pt` | 8 | Tables 1, 2, 4, 5, 10, 12–18 | Main Stage-1 `+DMMA` checkpoints (official 400-ep `sim_detr`, code-fixed `bam_detr`) |
| `checkpoints/dmma_geq_auroc/<bb>/best_head.pt` | 8 | Tables 1, 2, 4, 5, 8–10, 15–18 | Frozen Stage-2 GEQ heads trained on top of `+DMMA` (paired with `fusion/<bb>.json`) |
| `checkpoints/dmma_joint_ft/<bb>/best.pt` | 8 | Tables 4, 15, 16 | End-to-end Joint Fine-Tuning Stage-2 checkpoints across all 8 backbones |
| `checkpoints/dmma_abc/{none,A,B,C,AB,AC,BC}/<bb>/best.pt` | 56 | Tables 3, 11 | Full $2^3$ DMMA component ablation (`A=RTR`, `B=GSD`, `C=DQR`, `none=Id. Ctrl`), unified 200-ep `bs=8, lr=3e-5` protocol |
| `checkpoints/dmma_abc/ABC/sim_detr/best.pt` | 1 | Tables 3, 11 | Unified 200-ep `lr=3e-5` `Sim-DETR` Full DMMA checkpoint (`21.34 / 20.46`) for strictly matched $2^3$ ablation |
| `checkpoints/ablation_capacity_lbind/{mlp_adapter,rtr_noloss,dmma_noloss,baseline_native_lbind}/{moment_detr,qd_detr,bam_detr}/best.pt` | 12 | Table 12 (`tab_r1`) | Decoupling $\mathcal{L}_{\text{bind}}$ vs parameter capacity (+0.99M zero-init MLP adapter, w/o $\mathcal{L}_{\text{bind}}$, native $\mathcal{L}_{\text{bind}}$) |
| `checkpoints/ablation_sa_qd/{moment_detr,qd_detr,cg_detr,bam_detr}/best.pt` | 4 | Table 13 (`tab_r2`), Fig. 3 | `-SA+QD` multi-moment baseline across 4 representative DETR backbones |
| `checkpoints/qvm2/{stage1,stage2}/{moment_detr,cg_detr,sim_detr}/{baseline,dmma}/best.pt` | 12 | Tables 6, 17(c), 19, 21 | Open-domain QV-M²-GMR Stage-1 & Stage-2 checkpoints across 17 video-disjoint splits |
| `checkpoints/flashvtg/{baseline.ckpt,best_auroc.pt}` | 2 | Tables 2, 22 | Non-DETR FlashVTG-GMR baseline and frozen Stage-2 GEQ head |
| **Total Active Checkpoints** | **127** | **All Main & Appendix Tables** | Backups of replaced pre-sync weights are stored outside git under `checkpoint_backups/pre_20261204/` |

---

## 2. One-Command Reproduction Commands

### Verify Checkpoint & Feature Integrity (127 Checkpoints)
```bash
./reproduce.sh verify --sha256
```

### Reproduce All 6 Main-Paper Tables (Live GPU Inference + Cell-by-Cell Verification)
```bash
# Dual-GPU, 4 concurrent workers per GPU (recomputes every checkpoint from scratch):
./reproduce.sh main-tables --tables 1 2 3 4 5 6 \
  --devices cuda:0 cuda:1 --jobs-per-device 4 \
  --output runs/verify_paper --verify --save-results

# Optional: skip Table 2 latency timing benchmarks:
./reproduce.sh main-tables --tables 1 2 3 4 5 6 --skip-latency \
  --devices cuda:0 cuda:1 --jobs-per-device 4 --verify --save-results
```

### Reproduce Appendix Tables (Tables 8, 9, 12, 13a, 14–18)
```bash
./reproduce.sh appendix-tables \
  --main-preds runs/verify_paper \
  --devices cuda:0 cuda:1 --jobs-per-device 4 \
  --output runs/verify_appendix --verify --save-results
```

### Standalone Non-DETR FlashVTG-GMR (Appendix Table 22)
```bash
./reproduce.sh flashvtg test --published-head --device cuda:0
```

---

## 3. Verified Live-Inference Summary (2026-12-04)

| Scope | Paper Table | Verified Cells | Max Diff | Saved Output |
| :--- | :--- | :---: | :---: | :--- |
| Main Table 1 | `tab:main_8backbones` (8-BB Soccer-GMR) | **270 / 270 PASS** | `0.0000` | `results/main_tables/table1_main.{md,csv}` |
| Main Table 2 | `tab:mllm_comparison` (MLLMs + FlashVTG + DETRs) | **18 / 18 PASS** | `0.0000` | `results/main_tables/table2_mllm_comparison.{md,csv}` |
| Main Table 3 | `tab:dmma_abc_ablation` ($2^3$ DMMA + Id. Ctrl) | **36 / 36 PASS** | `0.0000` | `results/main_tables/table3_dmma_abc.{md,csv}` |
| Main Table 4 | `tab:geq_operating_points` (Stage-2 GEQ & Joint FT) | **36 / 36 PASS** | `0.0100` | `results/main_tables/table4_geq_ablation.{md,csv}` |
| Main Table 5 | `tab:query_style_robustness` (8-BB Zero-Shot Styles) | **25 / 25 PASS** | `0.0100` | `results/main_tables/table5_query_style_8bb.{md,csv}` |
| Main Table 6 | `tab:qvm2_main` (QV-M²-GMR 17-split) | **30 / 30 PASS** | `0.0000` | `results/main_tables/table6_qvm2.{md,csv}` |
| Appendix Tables 8, 9, 12–18 | `tab:supp_cv`, `tab_r1`–`tab_r6`, `tab:supp_geq_full` | **12 / 12 PASS** | `<= 0.01` | `results/appendix_tables/*.csv` |
