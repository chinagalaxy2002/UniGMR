# UniGMR Main-Paper Results Report

This report summarizes the machine-verified results for **Tables 1–5** (pages 1–6) of `UniGMR_ICME2027.pdf`, evaluated directly by live inference from the **110 archived validation-selected checkpoints** (`test_used = False`). All scores are percentages.

[Reproduction guide](../README.md) · [Machine-verified main tables](main_tables/README.md) · [Paper LaTeX tables](tables/) · [Checkpoint manifest](checkpoints.csv) · [Method mapping](table_methods.csv)

## 1. Table 1 — Soccer-GMR 8-Backbone Macro Results

Eight DETR backbones (`moment_detr`, `qd_detr`, `cg_detr`, `sim_detr`, `eatr`, `bm_detr`, `bam_detr`, `uvcom`) evaluated on **Standard** (1,036 queries) and **Full-Decodable** (2,970 queries). `G@1` is validation-calibrated `R85 G-mIoU@1` ($\text{TPR}\ge 85\%$); `G-AUC` is threshold-integrated calibrated `G-mIoU@1 AUC`.

| Split | Method | mAP ↑ | Multi.AP ↑ | AUROC ↑ | G@1 (R85) ↑ | G-AUC ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Standard | Baseline | 13.69 | 14.37 | 74.17 | 24.72 | 34.81 |
| Standard | + DMMA | **17.70** | **19.46** | 76.25 | 29.16 | 36.99 |
| Standard | **UniGMR** | **17.70** | **19.46** | **76.94** | **31.90** | **37.05** |
| Full-Decodable | Baseline | 12.21 | 11.19 | 80.24 | 23.85 | 33.18 |
| Full-Decodable | + DMMA | **16.40** | **15.18** | 79.98 | 29.36 | 35.75 |
| Full-Decodable | **UniGMR** | **16.40** | **15.18** | **82.24** | **31.51** | **35.96** |

Verification: **270 / 270 cells PASS (`max_diff = 0.00`)**. [Full per-backbone Table 1](main_tables/table1_main.md) · [CSV](main_tables/table1_main.csv) · [LaTeX](tables/table1_main.tex)

## 2. Table 2 — Stage-1 DMMA Component Ablation (8-Backbone Macro)

$2^3$ factorial ablation of **RTR ($\mathcal{L}_{\text{bind}}$)** (`A`), **GSD** (`B`), and **DQR** (`C`) across all eight backbones.

| RTR ($\mathcal{L}_{\text{bind}}$) | DQR | GSD | Variant | Std mAP ↑ | Std Multi.AP ↑ | Full mAP ↑ | Full Multi.AP ↑ |
| :---: | :---: | :---: | --- | ---: | ---: | ---: | ---: |
| -- | -- | -- | `baseline` | 13.69 | 14.37 | 12.21 | 11.19 |
| -- | ✓ | -- | `abc-C` | 12.55 | 12.17 | 11.27 | 9.54 |
| -- | -- | ✓ | `abc-B` | 10.12 | 9.85 | 9.20 | 7.74 |
| -- | ✓ | ✓ | `abc-BC` | 9.08 | 8.44 | 8.15 | 6.83 |
| ✓ | -- | -- | `abc-A` | 15.05 | 15.08 | 13.56 | 11.79 |
| ✓ | ✓ | -- | `abc-AC` | 15.02 | 14.54 | 14.15 | 12.73 |
| ✓ | -- | ✓ | `abc-AB` | 15.79 | 17.17 | 14.40 | 13.44 |
| ✓ | ✓ | ✓ | `dmma` | **17.70** | **19.46** | **16.40** | **15.18** |

Verification: **32 / 32 cells PASS (`max_diff = 0.00`)**. [Table 2 Markdown](main_tables/table2_dmma_abc.md) · [Per-backbone CSV](main_tables/table2_dmma_abc_per_backbone.csv) · [LaTeX](tables/table4_dmma_abc.tex)

## 3. Table 3 — Stage-2 GEQ, Fusion, and Joint FT Ablation (8-Backbone Macro)

| Method | Std AUROC ↑ | Std G@1 ↑ | Std G-AUC ↑ | Full AUROC ↑ | Full G@1 ↑ | Full G-AUC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (GMR) | 74.17 | 24.72 | 34.81 | 80.24 | 23.85 | 33.18 |
| Baseline + GEQ | 74.38 | 27.34 | 34.87 | 81.51 | 26.53 | 33.39 |
| + DMMA (Stage 1) | 76.25 | 29.16 | 36.99 | 79.98 | 29.36 | 35.75 |
| + GEQ (Frozen) | 76.59 | 31.14 | 36.32 | **82.27** | 30.87 | 35.22 |
| UniGMR (Joint FT) | 76.22 | 30.15 | 37.04 | 81.20 | 29.95* | 35.70 |
| **UniGMR (Ours)** | **76.94** | **31.90** | **37.05** | 82.24 | **31.51** | **35.96** |

*(\*Paper reports `29.96` due to averaging 2-decimal rounded per-backbone values vs. full-precision floats; `max_diff = 0.01`.)*
Verification: **36 / 36 cells PASS (`max_diff = 0.01`)**. [Table 3 Markdown](main_tables/table3_geq_ablation.md) · [CSV](main_tables/table3_geq_ablation.csv) · [LaTeX](tables/table2_geq_ablation.tex)

## 4. Table 4 — Open-Domain QV-M²-GMR (17 Disjoint Splits)

3-backbone macro (`moment_detr`, `cg_detr`, `sim_detr`) over 17 strictly video-disjoint ID/OOD negative splits (`R90 G@1` at validation $\text{TPR}\ge 90\%$):

| Model / Macro | Method | mAP ↑ | Multi.AP ↑ | AUROC ↑ | R90 G@1 ↑ | G-AUC ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M-DETR | UniGMR | 16.81 | 13.03 | 94.89 | 50.96 | 47.79 |
| CG | UniGMR | 28.73 | 24.70 | 94.58 | 55.72 | 52.17 |
| Sim | UniGMR | 33.37 | 28.32 | 96.13 | 57.55 | 54.61 |
| **3-Backbone Macro** | Baseline | 25.36 | 21.74 | 94.87 | 53.45 | 50.42 |
| **3-Backbone Macro** | + DMMA | **26.30** | **22.02** | 95.14 | 54.12 | 51.32 |
| **3-Backbone Macro** | **UniGMR** | **26.30** | **22.02** | **95.20** | **54.74** | **51.52** |

Verification: **30 / 30 cells PASS (`max_diff = 0.00`)**. [Table 4 Markdown](main_tables/table4.md) · [Summary CSV](main_tables/table4_summary.csv) · [Per-split CSV](main_tables/table4_per_split.csv) · [LaTeX](tables/table1b_qvm2.tex)

## 5. Table 5 — Efficiency & Accuracy vs. Video MLLMs and FlashVTG-GMR (Standard Split)

| Method | Params | Paper Latency | AUROC ↑ | mAP ↑ | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| VideoJev-4B | 4,000M | >7,500 ms | 64.18 | 1.98 | Archived shard replay |
| Video-ORA-4B | 4,000M | >11,000 ms | 62.44 | 1.61 | Archived shard replay |
| TimeLens2-4B | 4,000M | >14,000 ms | 58.79 | 1.79 | Archived shard replay |
| FlashVTG-GMR | 10.60M | 21.6 ms | 76.49 | **26.29** | Live checkpoint |
| FlashVTG-GMR+Stage-2 | 12.71M | 23.9 ms | 76.77 | **26.29** | Live checkpoint |
| M-DETR+UniGMR | 7.46M | 15.5 ms | 75.90 | 13.35 | Live checkpoint |
| CG+UniGMR | 15.78M | 35.7 ms | 77.51 | 18.76 | Live checkpoint |
| Sim+UniGMR | 13.71M | 42.8 ms | 77.46 | 21.34 | Live checkpoint |
| BAM+UniGMR | 17.66M | 86.5 ms | **78.34** | 24.21 | Live checkpoint |

Verification: **18 / 18 non-cited discriminative/specialist cells PASS (`max_diff = 0.00`)**. [Table 5 Markdown](main_tables/table5_mllm_efficiency.md) · [CSV](main_tables/table5_mllm_efficiency.csv) · [External MLLM provenance](external_mllm.csv) · [LaTeX](tables/table_supp_mllm.tex)

## 6. Verification Provenance

- **Total main-paper cells verified**: **386 / 386 PASS** via `./reproduce.sh main-tables --tables 1 2 3 4 5 --verify`.
- **Archived checkpoints**: All **110 checkpoints** (`98` Soccer-GMR + `12` QV-M²-GMR) are strictly validation-selected (`test_used = False`) and hash-verified via `./reproduce.sh verify --sha256` against [checkpoints.csv](checkpoints.csv).
- **Training provenance**: [paper_method_training_budgets.csv](paper_method_training_budgets.csv) · [Main tables summary](main_tables/README.md).
