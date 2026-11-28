<div align="center">

# UniGMR

**Unified Existence Decoupling and Query Decollapsing for Generalized Moment Retrieval**

*End-to-End Reproduction Guide for Main-Paper Tables (Tables 1–5, Pages 1–6 of `UniGMR_ICME2027.pdf`)*

[1. Environment](#1-environment-setup) · [2. Datasets & Checkpoints](#2-datasets-and-checkpoints-download) · [3. Quick Verify & Reproduce](#3-verify-and-reproduce-tables-1–5) · [Table 1](#table-1-soccer-gmr-8-backbone-main-comparison) · [Table 2](#table-2-stage-1-dmma-component-ablation) · [Table 3](#table-3-stage-2-geq-fusion-and-joint-ft-ablation) · [Table 4](#table-4-open-domain-qv-m²-gmr-17-splits) · [Table 5](#table-5-efficiency-and-accuracy-vs-video-mllms-and-flashvtg-gmr) · [Script Index](#script-index)

<img src="assets/fig2_unigmr_framework.png" width="900" alt="UniGMR architecture showing Stage-1 DMMA, frozen Stage-2 GEQ, and local-global fusion">

</div>

## Overview

**UniGMR** is a lightweight two-stage plug-in framework for Generalized Moment Retrieval (GMR) across null-set ($n^*{=}0$), single-moment ($n^*{=}1$), and multi-moment ($n^*{>}1$) queries:

1. **Stage 1 — Decollapsing Multi-Moment Adapter (DMMA)** ([interlayer_bind.py](src/soccergmr/modules/interlayer_bind.py)): inserted at the first decoder interlayer boundary ($H^{(1)} \mapsto \widetilde{H}^{(1)}$), combining foreground-anchored query-aware temporal re-binding (**RTR / $\mathcal{L}_{\text{bind}}$**), dominant-query regularization (**DQR**), and gradient-isolated slot differentiation (**GSD**).
2. **Stage 2 — Decoupled Global Event Query (GEQ) & Local–Global Fusion** ([geq.py](src/soccergmr/geq.py), [fusion/](fusion/)): strictly freezes Stage 1 to guarantee zero localization degradation, trains a progressive global presence query over text tokens and multi-layer encoder memories, and fuses global and local existence logits via validation-fitted non-negative $L_2$ logistic regression ($C=0.01$, $w_{\text{dmma}}, w_{\text{geq}} \ge 0$).

All **110 archived main-paper checkpoints** are strictly validation-selected (`test_used = False`), and every discriminative metric in **Tables 1–5** is verified by live inference directly from the packaged checkpoints (**386 / 386 cells PASS**).

---

## 1. Environment Setup

The reference environment targets Linux `x86_64`, Python `3.10`, PyTorch `2.6`, torchvision `0.21`, and CUDA `12.4`.

```bash
git clone -b main-tables-reproduction https://github.com/chinagalaxy2002/UniGMR.git
cd UniGMR

# Fresh GitHub clone (installs pinned versions into .venv):
./setup_environment.sh --online
# Or from a local offline delivery bundle containing .runtime/:
./setup_environment.sh --offline
```

- `reproduce.sh` automatically uses `.venv/bin/python`. To use an existing Python environment instead, set `export SOCCERGMR_PYTHON=/path/to/python`.
- Installing `gdown` (`pip install gdown`) or `rclone` plus `zstd` (`apt install zstd` or `conda install zstd`) enables command-line downloads and extraction below.
- See [environment/README.md](environment/README.md) and [environment/requirements-linux-x86_64-cu124.lock](environment/requirements-linux-x86_64-cu124.lock) for exact package pins.

---

## 2. Datasets and Checkpoints Download

All large assets (Soccer-GMR features, QV-M²-GMR features, 110 checkpoints, and archived 4B Video MLLM shards) extract into a single asset root `UNIGMR_ASSETS` (which defaults to the repository root if unset).

```bash
export UNIGMR_ASSETS="$PWD"          # or any separate directory outside the git checkout
DOWNLOAD_DIR="$PWD/../unigmr_downloads"
mkdir -p "$UNIGMR_ASSETS" "$DOWNLOAD_DIR"
```

### 2.1 Asset Sources Summary

| Asset Package | Covers | Hosting & Link |
| :--- | :--- | :--- |
| **Soccer-GMR Labels & Features** (`unigmr-data-*.tar.zst`, ~2.05 GB) | Tables 1, 2, 3, 5 (Standard, Full-Decodable, query styles & labels) | [GitHub Release `icme-reproduction-20261121.2`](https://github.com/chinagalaxy2002/UniGMR/releases/tag/icme-reproduction-20261121.2) |
| **Main-Paper Checkpoints + QV-M²-GMR Table 4 Eval + Table 5 MLLM Shards** (7.1 GB, 4 archives) | Tables 1–5 (all 110 checkpoints, Table 4 17-split eval data, Table 5 MLLM shards) | [Google Drive: `UniGMR_MainPaper_Reproduction_20261127`](https://drive.google.com/drive/folders/1_vwUpJVhe_f5A3EokSboMO8ZDDa9Na3A) |
| **QV-M²-GMR Full Training Dataset & 12,562-Clip Feature Bank** (~6.1 GB, optional for retraining) | Table 4 full Stage-1/Stage-2 training from scratch | [Google Drive: `UniGMR_QVM2_GMR_Dataset_20261124`](https://drive.google.com/drive/folders/1hC7QfyjQDTy9A9ma_DtsCHSGL8738XzS) |

### 2.2 Step A — Download Soccer-GMR Labels & Features (GitHub Release)

```bash
mkdir -p "$DOWNLOAD_DIR/soccergmr_data"
gh release download icme-reproduction-20261121.2 --repo chinagalaxy2002/UniGMR \
  --pattern 'unigmr-data-*.tar.zst' --pattern 'unigmr-data-SHA256SUMS' \
  --dir "$DOWNLOAD_DIR/soccergmr_data"

(
  set -e
  cd "$DOWNLOAD_DIR/soccergmr_data"
  sha256sum --check unigmr-data-SHA256SUMS
  for archive in unigmr-data-*.tar.zst; do
    tar --zstd -xf "$archive" -C "$UNIGMR_ASSETS"
  done
)
```

*(Without `gh`, download the five files directly from [GitHub Release `icme-reproduction-20261121.2`](https://github.com/chinagalaxy2002/UniGMR/releases/tag/icme-reproduction-20261121.2). Optional raw-video feature extraction instructions are in [docs/features.md](docs/features.md).)*

### 2.3 Step B — Download Main-Paper Checkpoints, Table 4 QV-M²-GMR Eval Suite & Table 5 MLLM Shards (Google Drive)

Download the folder [**`UniGMR_MainPaper_Reproduction_20261127`**](https://drive.google.com/drive/folders/1_vwUpJVhe_f5A3EokSboMO8ZDDa9Na3A) (contains 4 `.tar.zst` archives, `SHA256SUMS`, `checkpoints.csv`, and `README.md`):

<!-- GDRIVE_DIRECT_LINKS_START -->
| File | Size | SHA-256 (prefix) | Contents | Direct Link |
| :--- | ---: | :--- | :--- | :--- |
| `unigmr-checkpoints-soccergmr-20261127.tar.zst` | 5.4 GiB | `d18131b10f03` | 98 Soccer-GMR checkpoints (Tables 1, 2, 3, 5) | [Download](https://drive.google.com/file/d/1vkl4_9JOEzvKuV9xOpAvYjxvlSgiqr54/view?usp=sharing) |
| `unigmr-checkpoints-qvm2-20261127.tar.zst` | 493 MiB | `c4b66bb1515d` | 12 QV-M²-GMR checkpoints (Table 4) | [Download](https://drive.google.com/file/d/1Seele4QQn49UjNH7zlTJT3u-R4vKkrr4/view?usp=sharing) |
| `unigmr-data-qvm2-table4-eval-20261127.tar.zst` | 1.1 GiB | `83072347339d` | QV-M²-GMR Table 4 17 disjoint splits & val/test features (`data/qvm2_gmr/`) | [Download](https://drive.google.com/file/d/11CsZ36F4OEsIOlvwt7wOkMcQg7GtkuPZ/view?usp=sharing) |
| `unigmr-recorded-mllm-table5-20261127.tar.zst` | 14 MiB | `81717a2fbcdc` | 4B Video MLLM shards (`recorded/video_mllm/`, `evidence/external_mllm/`) | [Download](https://drive.google.com/file/d/1gu0_H8QAhAzKFMPX8GN0sKcbwCEdxfmA/view?usp=sharing) |
| `SHA256SUMS` | 442 B | — | Archive SHA-256 checksums | [Download](https://drive.google.com/file/d/1olIGOfqmaDPAwVaRQPGgouIdIfAWCic5/view?usp=sharing) |
| `checkpoints.csv` | 17 KB | — | Per-checkpoint SHA-256 manifest (110 weights) | [Download](https://drive.google.com/file/d/1serC3wEt9aSh7wpEMlvDnXTecmUw2gwt/view?usp=sharing) |
<!-- GDRIVE_DIRECT_LINKS_END -->

```bash
# Option 1: Download the entire Google Drive folder via gdown
mkdir -p "$DOWNLOAD_DIR/main_bundle"
gdown --folder "https://drive.google.com/drive/folders/1_vwUpJVhe_f5A3EokSboMO8ZDDa9Na3A" \
  -O "$DOWNLOAD_DIR/main_bundle"

# Option 2: Or download via rclone / browser into "$DOWNLOAD_DIR/main_bundle"
# Verify SHA-256 checksums and extract into UNIGMR_ASSETS:
(
  set -e
  cd "$DOWNLOAD_DIR/main_bundle"
  sha256sum --check SHA256SUMS
  for archive in unigmr-*.tar.zst; do
    tar --zstd -xf "$archive" -C "$UNIGMR_ASSETS"
  done
)
```

### 2.4 Step C (Optional) — Full QV-M²-GMR Training Dataset (For Retraining Table 4 from Scratch)

To **evaluate and reproduce Table 4 from the archived checkpoints**, Step B above (`data/qvm2_gmr/`) is already sufficient. If you additionally want to **retrain QV-M²-GMR Stage 1 / Stage 2 from scratch**, download the full 12,562-clip pre-extracted feature bank from [**`UniGMR_QVM2_GMR_Dataset_20261124`**](https://drive.google.com/drive/folders/1hC7QfyjQDTy9A9ma_DtsCHSGL8738XzS):

```bash
REPO_ROOT="$PWD"
mkdir -p "$DOWNLOAD_DIR/qvm2_full_train"
gdown --folder "https://drive.google.com/drive/folders/1hC7QfyjQDTy9A9ma_DtsCHSGL8738XzS" \
  -O "$DOWNLOAD_DIR/qvm2_full_train"

(
  set -e
  cd "$DOWNLOAD_DIR/qvm2_full_train"
  sha256sum --check QVM2_GMR_SHA256SUMS
  for archive in UniGMR_qvm2_*.tar.zst; do
    tar --zstd -xf "$archive" -C "$REPO_ROOT"
  done
)
```

*(Raw `.mp4` videos are not needed because pre-extracted CLIP and SlowFast features are included. See [docs/qvm2_data.md](docs/qvm2_data.md) if rebuilding features from upstream QV-M² + Moment of Untruth annotations.)*

---

## 3. Verify and Reproduce Tables 1–5

Once Steps 1 and 2 are complete, verify every checkpoint and feature hash, then reproduce all five main-paper tables in a single command:

```bash
# 1. Verify SHA-256 of all 110 archived checkpoints and 8 Soccer-GMR splits
./reproduce.sh verify --sha256

# 2. Live checkpoint inference & cell-by-cell verification for ALL 5 main-paper tables
./reproduce.sh main-tables --tables 1 2 3 4 5 \
  --devices cuda:0 cuda:1 --jobs-per-device 4 --verify --save-results
```

*(Single GPU: `--devices cuda:0 --jobs-per-device 2`.)*

### Verified Main-Paper Table Map

| Paper Table | Benchmark & Scope | Archived Checkpoints | Verification Status | Verified Outputs |
| :--- | :--- | :--- | :---: | :--- |
| **Table 1** (`tab:main_8backbones`) | Soccer-GMR 8 DETR backbones × 3 methods + Macro (Std & Full) | `checkpoints/baseline_original/`, `checkpoints/dmma_main/`, `checkpoints/dmma_geq_auroc/`, `fusion/` | **PASS** (270/270, `max_diff=0.00`) | [table1_main.md](results/main_tables/table1_main.md) · [CSV](results/main_tables/table1_main.csv) |
| **Table 2** (`tab:dmma_abc_ablation`) | Stage-1 DMMA $2^3$ component ablation (8-backbone macro) | `checkpoints/baseline_original/`, `checkpoints/dmma_abc/{A,B,C,AB,AC,BC}/`, `checkpoints/dmma_main/` | **PASS** (32/32, `max_diff=0.00`) | [table2_dmma_abc.md](results/main_tables/table2_dmma_abc.md) · [CSV](results/main_tables/table2_dmma_abc.csv) |
| **Table 3** (`tab:geq_operating_points`) | Stage-2 GEQ, local–global fusion, and Joint FT ablation | `checkpoints/baseline_geq_auroc/`, `checkpoints/dmma_geq_auroc/`, `checkpoints/dmma_joint_ft/` | **PASS** (36/36, `max_diff=0.01`) | [table3_geq_ablation.md](results/main_tables/table3_geq_ablation.md) · [CSV](results/main_tables/table3_geq_ablation.csv) |
| **Table 4** (`tab:qvm2_main`) | Open-domain QV-M²-GMR across 17 video-disjoint ID/OOD splits (`R90 G@1`) | `checkpoints/qvm2/{stage1,stage2}/{moment_detr,cg_detr,sim_detr}/{baseline,dmma}/best.pt` | **PASS** (30/30, `max_diff=0.00`) | [table4.md](results/main_tables/table4.md) · [CSV](results/main_tables/table4_summary.csv) |
| **Table 5** (`tab:mllm_comparison`) | Generative Video MLLMs, FlashVTG-GMR (+Stage-2), and DETR+UniGMR | `checkpoints/flashvtg/`, `checkpoints/dmma_main/`, `checkpoints/dmma_geq_auroc/`, `recorded/video_mllm/` | **PASS** (18/18, `max_diff=0.00`) | [table5_mllm_efficiency.md](results/main_tables/table5_mllm_efficiency.md) · [CSV](results/main_tables/table5_mllm_efficiency.csv) |

Full verification log: [results/main_tables/README.md](results/main_tables/README.md) · Checkpoint manifest: [results/checkpoints.csv](results/checkpoints.csv) · Method mapping: [results/table_methods.csv](results/table_methods.csv).

---

## 4. Per-Table Reproduction Guide (Tables 1–5)

### Table 1: Soccer-GMR 8-Backbone Main Comparison

Evaluates `Baseline`, `+ DMMA`, and `UniGMR` across 8 DETR backbones (`moment_detr`, `qd_detr`, `cg_detr`, `sim_detr`, `eatr`, `bm_detr`, `bam_detr`, `uvcom`) on **Standard** (1,036 queries) and **Full-Decodable** (2,970 queries). `G@1` is validation-calibrated `R85 G-mIoU@1` ($\text{TPR}\ge 85\%$); `G-AUC` is threshold-integrated calibrated `G-mIoU@1 AUC`.

**8-Backbone Macro Results (%):**

| Split | Method | mAP ↑ | Multi.AP ↑ | AUROC ↑ | G@1 (R85) ↑ | G-AUC ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Standard | Baseline | 13.69 | 14.37 | 74.17 | 24.72 | 34.81 |
| Standard | + DMMA | **17.70** | **19.46** | 76.25 | 29.16 | 36.99 |
| Standard | **UniGMR** | **17.70** | **19.46** | **76.94** | **31.90** | **37.05** |
| Full-Decodable | Baseline | 12.21 | 11.19 | 80.24 | 23.85 | 33.18 |
| Full-Decodable | + DMMA | **16.40** | **15.18** | 79.98 | 29.36 | 35.75 |
| Full-Decodable | **UniGMR** | **16.40** | **15.18** | **82.24** | **31.51** | **35.96** |

- **Reproduce & verify Table 1 from checkpoints**:
  ```bash
  ./reproduce.sh main-tables --tables 1 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify
  ```
- **Single-backbone checkpoint inference**:
  ```bash
  ./reproduce.sh infer --backbone moment_detr --method unigmr \
    --split test_standard test_full --device cuda:0
  ```
- **Retrain from scratch (optional)**:
  ```bash
  out=runs/retrain_table1
  ./reproduce.sh train --backbone moment_detr --method baseline --device cuda:0 --output "$out"
  ./reproduce.sh train --backbone moment_detr --method dmma --device cuda:0 --output "$out"

  stage1="$out/moment_detr/dmma/best.pt"
  ./reproduce.sh train --backbone moment_detr --method dmma-geq \
    --stage1-checkpoint "$stage1" --device cuda:0 --output "$out"

  head="$out/moment_detr/dmma-geq/runs/moment_detr/best_auroc.pt"
  ./reproduce.sh infer --backbone moment_detr --method unigmr \
    --stage1-checkpoint "$stage1" --geq-checkpoint "$head" \
    --split test_standard test_full --device cuda:0 --output "$out/eval"
  ```

---

### Table 2: Stage-1 DMMA Component Ablation

$2^3$ factorial ablation of **RTR ($\mathcal{L}_{\text{bind}}$)**, **DQR**, and **GSD** across all 8 backbones on Soccer-GMR. In `checkpoints/dmma_abc/`, module letters map as **`A` = RTR ($\mathcal{L}_{\text{bind}}$)**, **`B` = GSD**, **`C` = DQR**.

**8-Backbone Macro Results (%):**

| RTR ($\mathcal{L}_{\text{bind}}$) | DQR | GSD | Archived Variant | Std mAP | Std Multi.AP | Full mAP | Full Multi.AP |
| :---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: |
| -- | -- | -- | `baseline_original` | 13.69 | 14.37 | 12.21 | 11.19 |
| -- | ✓ | -- | `dmma_abc/C` | 12.55 | 12.17 | 11.27 | 9.54 |
| -- | -- | ✓ | `dmma_abc/B` | 10.12 | 9.85 | 9.20 | 7.74 |
| -- | ✓ | ✓ | `dmma_abc/BC` | 9.08 | 8.44 | 8.15 | 6.83 |
| ✓ | -- | -- | `dmma_abc/A` | 15.05 | 15.08 | 13.56 | 11.79 |
| ✓ | ✓ | -- | `dmma_abc/AC` | 15.02 | 14.54 | 14.15 | 12.73 |
| ✓ | -- | ✓ | `dmma_abc/AB` | 15.79 | 17.17 | 14.40 | 13.44 |
| ✓ | ✓ | ✓ | `dmma_main` (Full DMMA) | **17.70** | **19.46** | **16.40** | **15.18** |

- **Protocol note**: All 6 partial ablations (`A, B, C, AB, AC, BC`) share identical Stage-1 hyperparameters (`AdamW`, `bs=8`, `lr=3e-5`, `wd=1e-4`, `max_epochs=200`, `seed=2023`, `Val mAP` selection) with `patience=20` across all 8 backbones; `Full DMMA` uses `patience=50` on `moment_detr/qd_detr/cg_detr` and `patience=20` on the remaining 5 backbones.
- **Reproduce & verify Table 2 from checkpoints**:
  ```bash
  ./reproduce.sh main-tables --tables 2 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify
  ```
- **Single-variant inference / retraining**:
  ```bash
  ./reproduce.sh infer --backbone cg_detr --method abc-AC --split test_standard test_full --device cuda:0
  ./reproduce.sh train --backbone cg_detr --method abc-AC --device cuda:0 --output runs/retrain_table2
  ```

---

### Table 3: Stage-2 GEQ, Fusion, and Joint FT Ablation

Compares terminal-decoder existence heads, standalone frozen GEQ, end-to-end joint fine-tuning (`UniGMR (Joint FT)`), and frozen two-stage local–global fusion (`UniGMR (Ours)`) across all 8 backbones.

**8-Backbone Macro Results (%):**

| Method | Std AUROC | Std G@1 | Std G-AUC | Full AUROC | Full G@1 | Full G-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (GMR) | 74.17 | 24.72 | 34.81 | 80.24 | 23.85 | 33.18 |
| Baseline + GEQ | 74.38 | 27.34 | 34.87 | 81.51 | 26.53 | 33.39 |
| + DMMA (Stage 1) | 76.25 | 29.16 | 36.99 | 79.98 | 29.36 | 35.75 |
| + GEQ (Frozen) | 76.59 | 31.14 | 36.32 | **82.27** | 30.87 | 35.22 |
| UniGMR (Joint FT) | 76.22 | 30.15 | 37.04 | 81.20 | 29.96 | 35.70 |
| **UniGMR (Ours)** | **76.94** | **31.90** | **37.05** | 82.24 | **31.51** | **35.96** |

- **Protocol note**: All frozen Stage-2 GEQ rows (`Baseline + GEQ`, `+ GEQ (Frozen)`, `UniGMR`) strictly freeze Stage 1 and select by `Val AUROC` (`patience=20`). `UniGMR (Joint FT)` unfreezes Stage 1 (`lr_native=1e-5`, `lr_head=3e-5`, `stage='gmr_geq'`, selected by `min Val Orc-gap (%)`), followed by validation-fitted non-negative fusion.
- **Reproduce & verify Table 3 from checkpoints**:
  ```bash
  ./reproduce.sh main-tables --tables 3 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify
  ```
- **Single-backbone inference / retraining**:
  ```bash
  ./reproduce.sh infer --backbone moment_detr --method baseline-geq --split test_standard test_full --device cuda:0
  ./reproduce.sh infer --backbone moment_detr --method dmma-geq --split test_standard test_full --device cuda:0
  ./reproduce.sh infer --backbone moment_detr --method joint-ft --split test_standard test_full --device cuda:0

  ./reproduce.sh train --backbone moment_detr --method baseline-geq --device cuda:0 --output runs/retrain_table3
  ./reproduce.sh train --backbone moment_detr --method joint-ft --device cuda:0 --output runs/retrain_table3
  ```

---

### Table 4: Open-Domain QV-M²-GMR (17 Splits)

Evaluates `Baseline`, `+ DMMA`, and `UniGMR` on **QV-M²-GMR** across 3 DETR backbones (`moment_detr`, `cg_detr`, `sim_detr`) over **17 strictly video-disjoint ID/OOD negative splits** (1 fixed 100% ID split + 4 consecutive seeds each for 75%/50%/25%/0% ID; zero train/val video overlap). Given high baseline AUROC (~95%), Table 4 reports **`R90 G@1`** at validation-selected $\text{TPR}\ge 90\%$.

**Results (17-Split Mean, %):**

| Model / Macro | Method | mAP ↑ | Multi.AP ↑ | AUROC ↑ | R90 G@1 ↑ | G-AUC ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| M-DETR | UniGMR | **16.81** (+0.73) | **13.03** (+0.42) | **94.89** (+0.56) | **50.96** (+1.16) | **47.79** (+0.61) |
| CG | UniGMR | **28.73** (+0.40) | **24.70** (+0.00) | 94.58 (-0.66) | **55.72** (+1.52) | **52.17** (+1.18) |
| Sim | UniGMR | **33.37** (+1.71) | **28.32** (+0.41) | **96.13** (+1.09) | **57.55** (+1.19) | **54.61** (+1.52) |
| **3-Backbone Macro** | Baseline | 25.36 | 21.74 | 94.87 | 53.45 | 50.42 |
| **3-Backbone Macro** | + DMMA | **26.30** | **22.02** | 95.14 | 54.12 | 51.32 |
| **3-Backbone Macro** | **UniGMR** | **26.30** (+0.94) | **22.02** (+0.28) | **95.20** (+0.33) | **54.74** (+1.29) | **51.52** (+1.10) |

- **Reproduce & verify Table 4 from checkpoints** (uses `checkpoints/qvm2/` and `data/qvm2_gmr/` from Step 2.3):
  ```bash
  ./reproduce.sh qvm2 table4 --devices cuda:0 cuda:1 --jobs-per-device 3 --verify
  # Or via the unified runner:
  ./reproduce.sh main-tables --tables 4 --devices cuda:0 cuda:1 --jobs-per-device 3 --verify
  ```
- **Retrain Stage 1 / Stage 2 on QV-M²-GMR (optional, requires Step 2.4 full training bank)**:
  ```bash
  ./reproduce.sh qvm2 stage1 --exp-root runs/qvm2_gmr --backbone moment_detr --method dmma --device cuda:0
  ./reproduce.sh qvm2 stage2 --exp-root runs/qvm2_gmr --backbone moment_detr --method dmma --device cuda:0
  ```

---

### Table 5: Efficiency and Accuracy vs. Video MLLMs and FlashVTG-GMR

Compares discriminative DETR+UniGMR models and non-DETR `FlashVTG-GMR` (+Stage-2) against general 4B–32B Video MLLMs and 4B temporal grounding specialists on Soccer-GMR **Standard** (1,036 queries; single RTX 3090 GPU latency at batch size 1 over pre-extracted features).

**Verified Non-Cited Rows (Standard Split, %):**

| Method | Params | Paper Latency | AUROC ↑ | mAP ↑ | Provenance |
| :--- | ---: | ---: | ---: | ---: | :--- |
| VideoJev-4B | 4,000M | >7,500 ms | 64.18 | 1.98 | Archived shard replay (`recorded/video_mllm/`) |
| Video-ORA-4B | 4,000M | >11,000 ms | 62.44 | 1.61 | Archived shard replay (`recorded/video_mllm/`) |
| TimeLens2-4B | 4,000M | >14,000 ms | 58.79 | 1.79 | Archived shard replay (`recorded/video_mllm/`) |
| FlashVTG-GMR | 10.60M | 21.6 ms | 76.49 | **26.29** | Live checkpoint (`checkpoints/flashvtg/baseline.ckpt`) |
| FlashVTG-GMR+**Stage-2** | 12.71M | 23.9 ms | 76.77 | **26.29** | Live checkpoint (`checkpoints/flashvtg/best_auroc.pt`) |
| M-DETR+**UniGMR** | 7.46M | 15.5 ms | 75.90 | 13.35 | Live checkpoint (Table 1 pair) |
| CG+**UniGMR** | 15.78M | 35.7 ms | 77.51 | 18.76 | Live checkpoint (Table 1 pair) |
| Sim+**UniGMR** | 13.71M | 42.8 ms | 77.46 | 21.34 | Live checkpoint (Table 1 pair) |
| BAM+**UniGMR** | 17.66M | 86.5 ms | **78.34** | 24.21 | Live checkpoint (Table 1 pair) |

*(General MLLM rows `TimeChat-7B`, `TRACE-7B`, `Qwen3-VL-4B/8B/32B (ZS)`, and `Qwen3-VL-4B (GRPO)` are cited from [Ding et al., 2026]; provenance is recorded in [results/external_mllm.csv](results/external_mllm.csv).)*

- **Reproduce & verify Table 5**:
  ```bash
  ./reproduce.sh main-tables --tables 5 --devices cuda:0 --verify
  ```
- **Run individual components or retrain FlashVTG Stage-2**:
  ```bash
  ./reproduce.sh mllm --model all --split standard
  ./reproduce.sh flashvtg prepare --published-head
  ./reproduce.sh flashvtg test --published-head --device cuda:0
  ./reproduce.sh flashvtg benchmark --published-head --device cuda:0
  ./reproduce.sh flashvtg all --device cuda:0 --output runs/flashvtg_retrain   # optional retrain
  for bb in moment_detr cg_detr sim_detr bam_detr; do
    ./reproduce.sh latency --backbone "$bb" --device cuda:0 --output runs/latency
  done
  ```

---

## Asset Directory Layout

```text
UNIGMR_ASSETS/                             # Defaults to repository root
├── checkpoints/                           # 110 verified checkpoints (Google Drive bundle)
│   ├── baseline_original/<bb>/            # Table 1, 2, 3 Baseline checkpoints (8)
│   ├── baseline_geq_auroc/<bb>/           # Table 3 Baseline+GEQ heads (8)
│   ├── dmma_main/<bb>/best.pt             # Table 1, 2, 3, 5 pure Val-Best DMMA (8)
│   ├── dmma_geq_auroc/<bb>/best_head.pt   # Table 1, 3, 5 frozen DMMA+GEQ heads (8)
│   ├── dmma_abc/{none,A,B,C,AB,AC,BC}/    # Table 2 DMMA component ablations (56)
│   ├── dmma_joint_ft/<bb>/best.pt         # Table 3 Joint FT checkpoints (8)
│   ├── qvm2/{stage1,stage2}/<bb>/<m>/     # Table 4 QV-M²-GMR checkpoints (12)
│   └── flashvtg/{baseline.ckpt,best_auroc.pt} # Table 5 FlashVTG-GMR checkpoints (2)
├── fusion/<bb>.json                       # Table 1, 3, 5 validation-fitted fusion weights (8, in Git)
├── configs/                               # Per-backbone Stage-1, Stage-2, ABC, Joint FT & FlashVTG configs (in Git)
├── data/
│   ├── labels/                            # Soccer-GMR splits (GitHub Release)
│   ├── SoccerGMR_release_data_20261113/   # Soccer-GMR CLIP, SlowFast, text arrays (GitHub Release)
│   └── qvm2_gmr/                          # Table 4 annotations, 17 disjoint splits & eval features (Google Drive)
├── recorded/video_mllm/                   # Table 5 archived 4B Video MLLM shards (Google Drive)
├── evidence/external_mllm/                # Table 5 reference MLLM summaries (Google Drive)
├── repro/                                 # Unified reproduction, training & evaluation scripts (in Git)
└── results/
    ├── main_tables/                       # Machine-verified Tables 1–5 (MD, CSV, JSON, in Git)
    ├── checkpoints.csv                    # SHA-256 & byte manifest for all 110 checkpoints (in Git)
    ├── table_methods.csv                  # Method-to-checkpoint mapping (in Git)
    └── paper_method_training_budgets.csv  # Training budgets & Val-selection provenance (in Git)
```

---

## Script Index

All commands run from the repository root via `./reproduce.sh`.

| Script | Example Command | Purpose |
| :--- | :--- | :--- |
| [setup_environment.sh](setup_environment.sh) | `./setup_environment.sh --online` | Install the pinned Python/PyTorch environment in `.venv` |
| [verify.py](repro/verify.py) | `./reproduce.sh verify --sha256` | Verify SHA-256 hashes of all 110 checkpoints and 8 data splits |
| [main_tables.py](repro/main_tables.py) | `./reproduce.sh main-tables --tables 1 2 3 4 5 --verify` | Live checkpoint reproduction & cell-level verification for Tables 1–5 |
| [eval_table4.py](repro/qvm2/eval_table4.py) | `./reproduce.sh qvm2 table4 --verify` | Live checkpoint evaluation for Table 4 (QV-M²-GMR 17 disjoint splits) |
| [training.py](repro/training.py) | `./reproduce.sh train --backbone moment_detr --method dmma` | Train Soccer-GMR Stage 1 (`baseline`, `dmma`, `abc-*`), Stage 2 (`baseline-geq`, `dmma-geq`), or `joint-ft` |
| [inference.py](repro/inference.py) | `./reproduce.sh infer --backbone moment_detr --method unigmr` | Single-backbone checkpoint inference and metric scoring on Soccer-GMR |
| [qvm2/pipeline.py](repro/qvm2/pipeline.py) | `./reproduce.sh qvm2 stage1 --exp-root runs/qvm2_gmr --backbone moment_detr --method dmma` | Train Stage 1 / Stage 2 models on QV-M²-GMR |
| [flashvtg.py](repro/flashvtg.py) | `./reproduce.sh flashvtg test --published-head --device cuda:0` | Prepare, train, evaluate, and benchmark FlashVTG-GMR + Stage-2 (Table 5) |
| [mllm.py](repro/mllm.py) | `./reproduce.sh mllm --model all --split standard` | Score archived 4B Video MLLM prediction shards (Table 5) |
| [latency.py](repro/latency.py) | `./reproduce.sh latency --backbone moment_detr --device cuda:0 --output runs/latency` | Single-GPU latency and parameter benchmark for DETR+UniGMR (Table 5) |
| [features.py](repro/features.py) | `./reproduce.sh features --help` | Optional raw-video CLIP/SlowFast feature extraction |

*(Additional supplementary/appendix helpers remain available via `./reproduce.sh --help`.)*

---

## License

UniGMR code is released under the [MIT License](LICENSE). Vendored backbones, FlashVTG-GMR, and feature extraction utilities retain their respective upstream licenses ([FlashVTG notices](code/flashvtg_gmr_upstream/UPSTREAM.md), [Lighthouse/CLIP notices](code/feature_extraction/UPSTREAM.md)).
