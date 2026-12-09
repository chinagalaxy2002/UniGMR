<div align="center">

# UniGMR

**UniGMR: Unified Multi-Moment Modeling and Existence Decoupling for Generalized Moment Retrieval**

*Complete Training, Testing, and Reproduction Guide for Main-Paper Tables 1–3, Fig. 3, and Supplementary Ablations*

[Overview](#overview) · [1. Environment](#1-environment-setup) · [2. Datasets & Checkpoints](#2-datasets-and-checkpoints-download) · [3. Quick Test & Verify](#3-quick-verification-and-full-testing) · [4. Main Paper (Tables 1–3 & Fig. 3)](#4-main-paper-results-testing-and-training) · [5. Supplementary Material](#5-supplementary-material-reproduction) · [6. Retraining All 131 Checkpoints](#6-complete-training-from-scratch-all-131-checkpoints) · [7. Layout & Script Index](#7-repository-layout-and-script-index)

<img src="assets/fig2_unigmr_framework.png" width="900" alt="UniGMR architecture showing Stage-1 DMMA, frozen Stage-2 GEQ, and local-global existence fusion">

</div>

## Overview

**UniGMR** is a lightweight two-stage plug-in framework for Generalized Moment Retrieval (GMR) across null-set ($n^*{=}0$), single-moment ($n^*{=}1$), and multi-moment ($n^*{>}1$) queries:

1. **Stage 1 — Diversified Multi-Moment Adapter (DMMA)** ([interlayer_bind.py](src/soccergmr/modules/interlayer_bind.py)): inserted between Decoder Layer 1 and Layers $2 \dots L$ ($H^{(1)} \mapsto \widetilde{H}^{(1)}$, $0.99\text{M}$ params) following an *anchor-then-differentiate* strategy over a shared text-conditioned probing kernel:
   - **RTR / $\mathcal{L}_{\text{bind}}$** (Query-Aware Temporal Re-Binding): anchors slot attention onto ground-truth spans to suppress background clutter.
   - **DQR** (Dominant-Query Regularization): softly refreshes over-dominant slots during post-warmup training (zero overhead at inference).
   - **GSD** (Gradient-Isolated Slot Differentiation): removes stop-gradient common-mode context across slots to specialize distinct moments.
2. **Stage 2 — Decoupled Global Event Query (GEQ) & Local–Global Fusion** ([geq.py](src/soccergmr/geq.py), [fusion/](fusion/)): strictly freezes Stage 1 so multi-moment localization is preserved, trains a learnable Global Event Query progressively over frozen text tokens $T$ and multi-layer encoder memories $\{M_1, \dots, M_L\}$ ($1.58\text{--}2.11\text{M}$ params), and fuses local and global presence logits via validation-fitted non-negative $L_2$-regularized logistic regression ($C=0.01$, $w_{\text{dmma}}, w_{\text{geq}} \ge 0$).

### Evaluation Metrics
- **Localization** ($n^* \ge 1$): overall **mAP**, multi-moment **M.AP** ($n^* \ge 2$), and 1-to-1 matched **SlotPrec** (diagnostic on $n^* \ge 2$).
- **Verification & End-to-End GMR**: calibrated high-recall null-set rejection accuracy (**N-Acc**, true negative rate on $n^*=0$ at validation-calibrated $\text{TPR}\ge 85\%$ on Soccer-GMR and $\text{TPR}\ge 90\%$ on QV-M²-GMR), Generalized mean IoU@1 (**G@1**), and threshold-integrated **G-AUC** ($\tau \in [0, 1]$).

### Reproducibility Highlights
- **131 / 131 Validation-Selected Checkpoints**: Every checkpoint across Tables 1–3, Fig. 3, and all supplementary ablations (including full 8-backbone `-SA+QD` diagnostics) is strictly validation-selected (`test_used = False`) and SHA-256 indexed in [results/checkpoints.csv](results/checkpoints.csv).
- **100% Live GPU Testing**: All main-paper and supplementary tables are reproduced directly from archived weights under `checkpoints/`.
- **100% Retrainable from Pre-Extracted Features**: Standalone training scripts cover all **131 / 131 checkpoints** using pre-extracted CLIP/SlowFast `.npz` features (no raw `.mp4` videos required).

---

## 1. Environment Setup

Reference environment: Linux `x86_64`, Python `3.10`, PyTorch `2.6`, torchvision `0.21`, CUDA `12.4`.

```bash
git clone -b unigmr-reproduction https://github.com/chinagalaxy2002/UniGMR.git
cd UniGMR

# Fresh GitHub clone (installs pinned versions into .venv):
./setup_environment.sh --online
# Or from a local offline bundle containing .runtime/:
./setup_environment.sh --offline
```

- `./reproduce.sh` automatically uses `.venv/bin/python` (override via `export SOCCERGMR_PYTHON=/path/to/python`).
- Install `gdown` (`pip install gdown`) and `zstd` (`apt install zstd` or `conda install zstd`) for CLI downloads/extraction.
- Exact package pins: [environment/README.md](environment/README.md) · [environment/requirements-linux-x86_64-cu124.lock](environment/requirements-linux-x86_64-cu124.lock).

---

## 2. Datasets and Checkpoints Download

All large assets extract into `UNIGMR_ASSETS` (defaults to the repository root if unset). No raw `.mp4` videos or external LLM weights are needed.

```bash
export UNIGMR_ASSETS="$PWD"          # or any directory outside the git checkout
DOWNLOAD_DIR="$PWD/../unigmr_downloads"
mkdir -p "$UNIGMR_ASSETS" "$DOWNLOAD_DIR"
```

### Asset Sources Summary

| Asset Bundle | Covers | Hosting & Link |
| :--- | :--- | :--- |
| **Soccer-GMR Labels & Features** (`unigmr-data-*.tar.zst`, ~2.05 GiB) | Tables 1, 2, 3(b), Fig. 3 & Supplement (Standard, Full-Decodable & 4 query styles) | [GitHub Release `icme-reproduction-20261121.2`](https://github.com/chinagalaxy2002/UniGMR/releases/tag/icme-reproduction-20261121.2) |
| **Checkpoints + QV-M² Eval + 4B MLLM Shards** (~8.8 GiB, 127 ckpts) | Live testing & verification for Tables 1–3, Fig. 3 & Supplement | [Google Drive: `UniGMR_Reproduction_20261204`](https://drive.google.com/drive/folders/1sIk8akwI35MIrdamGIOT8HmCSF_se4PT) |
| **8-BB `-SA+QD` Addendum** (~165 MiB, 4 ckpts + 131 manifest) | Completes all 131/131 checkpoints for full 8-BB Fig. 3(a) & Supp. Table S3 | [Google Drive: `UniGMR_Reproduction_Addendum_20261209`](https://drive.google.com/drive/folders/16l8MLx1Qo_RjLy4kweBSwAEuuHoZ1Qob) |
| **QV-M²-GMR Full 12,562-Clip Training Bank** (~5.7 GiB, optional) | Retraining Table 3(a) QV-M²-GMR Stage 1 / Stage 2 from scratch | [Google Drive: `UniGMR_QVM2_GMR_Dataset_20261124`](https://drive.google.com/drive/folders/1hC7QfyjQDTy9A9ma_DtsCHSGL8738XzS) |

### 2.1 Soccer-GMR Labels & Features (GitHub Release)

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

*(Without `gh`, download the five files directly from [GitHub Release `icme-reproduction-20261121.2`](https://github.com/chinagalaxy2002/UniGMR/releases/tag/icme-reproduction-20261121.2). Optional raw-video feature extraction: [docs/features.md](docs/features.md).)*

### 2.2 Checkpoints, QV-M²-GMR Eval Suite & MLLM Shards (Google Drive)

Download [**`UniGMR_Reproduction_20261204`**](https://drive.google.com/drive/folders/1sIk8akwI35MIrdamGIOT8HmCSF_se4PT) (127 archived checkpoints + QV-M²-GMR 17-split eval data + 4B MLLM prediction shards) and the 4-checkpoint [**`UniGMR_Reproduction_Addendum_20261209`**](https://drive.google.com/drive/folders/16l8MLx1Qo_RjLy4kweBSwAEuuHoZ1Qob) bundle to populate all **131 / 131 verified checkpoints**:

<!-- GDRIVE_DIRECT_LINKS_START -->
| File | Size | SHA-256 (prefix) | Contents | Direct Link |
| :--- | ---: | :--- | :--- | :--- |
| `unigmr-checkpoints-main-baseline-20261204.tar.zst` | 944 MiB | `ede784cd69a2` | 16 Baseline & Baseline+GEQ checkpoints (Table 1, Fig. 3, Supp.) | [Download](https://drive.google.com/file/d/1BNzefaB01dP4qvoYRP_1xk5frzyXHx5i/view?usp=sharing) |
| `unigmr-checkpoints-main-dmma-20261204.tar.zst` | 1.14 GiB | `babc73092ca3` | 18 +DMMA, DMMA+GEQ & FlashVTG checkpoints (Tables 1, 3(b), Fig. 3, Supp.) | [Download](https://drive.google.com/file/d/1spDknf_uld1lflq4qDow3bU2omQFLL6m/view?usp=sharing) |
| `unigmr-checkpoints-main-jointft-20261204.tar.zst` | 1.12 GiB | `eb6dcf9d31b8` | 8 UniGMR Joint FT checkpoints (Supp. Stage-2 ablation) | [Download](https://drive.google.com/file/d/1DEVTVvpN87oyKRu2h45oEnA_sbsoBDvs/view?usp=sharing) |
| `unigmr-checkpoints-dmma-abc-part1-20261204.tar.zst` | 1.32 GiB | `a78881088252` | 32 DMMA $2^3$ ablation checkpoints: `none, A, B, C` (Table 2(a)) | [Download](https://drive.google.com/file/d/163gczB31ykdy3Zjym0-PqU9-kFhOy6bG/view?usp=sharing) |
| `unigmr-checkpoints-dmma-abc-part2-20261204.tar.zst` | 1.15 GiB | `d65dc48b31e6` | 25 DMMA $2^3$ ablation checkpoints: `AB, AC, BC, ABC/sim` (Table 2(a)) | [Download](https://drive.google.com/file/d/1Szu9T43q2leaEwSjb7d6qd3XLDbTk-yF/view?usp=sharing) |
| `unigmr-checkpoints-appendix-ablations-20261204.tar.zst` | 1.53 GiB | `c1f12339428f` | 16 capacity, Native $\mathcal{L}_{\text{bind}}$ & `-SA+QD` checkpoints (Table 2(b), Fig. 3(a), Supp.) | [Download](https://drive.google.com/file/d/1yVlgdbdJ_4SXy9IYHb445RDkzLCpAA3B/view?usp=sharing) |
| `unigmr-checkpoints-qvm2-20261127.tar.zst` | 492 MiB | `c4b66bb1515d` | 12 QV-M²-GMR Stage-1 & Stage-2 checkpoints (Table 3(a), Supp.) | [Download](https://drive.google.com/file/d/1vhCrRGJl4S4A_VDSukcoCBUcx-8jBZmE/view?usp=sharing) |
| `unigmr-data-qvm2-table4-eval-20261127.tar.zst` | 1.14 GiB | `83072347339d` | QV-M²-GMR 17-split eval data (`data/qvm2_gmr/`) | [Download](https://drive.google.com/file/d/1V7loZaaBt76sj3bH7RVvVAT_0OelVBE1/view?usp=sharing) |
| `unigmr-recorded-mllm-table5-20261127.tar.zst` | 14.3 MiB | `81717a2fbcdc` | 4B Video MLLM prediction shards (`recorded/video_mllm/`) | [Download](https://drive.google.com/file/d/1QRh7_3vSNb8-9TIt0_HDUfgMt2VB5hel/view?usp=sharing) |
| `SHA256SUMS` | 1.0 KB | `—` | Archive SHA-256 checksums (all 9 `.tar.zst` bundles) | [Download](https://drive.google.com/file/d/1ELQvHREV6RTqVAWSG0_3kmajwD8L32CY/view?usp=sharing) |
| `checkpoints.csv` | 20 KB | `—` | Per-checkpoint SHA-256 manifest (127 base bundle weights) | [Download](https://drive.google.com/file/d/1Dsv0Xr0pnZ6SdXoxVezfPDUFfZ7IMacj/view?usp=sharing) |
| `unigmr-checkpoints-saqd-8bb-addendum-20261209.tar.zst` | 165 MiB | `3c4c28e53505` | 4 remaining `-SA+QD` checkpoints (`bm_detr, eatr, sim_detr, uvcom`; Fig. 3(a), Table S3) | [Download](https://drive.google.com/file/d/19Mpr3yUHWMpMD7XhmU6uHUGWNwN7yLwW/view?usp=sharing) |
| `SHA256SUMS` *(Addendum)* | 120 B | `—` | SHA-256 checksum for the 8-BB `-SA+QD` addendum archive | [Download](https://drive.google.com/file/d/1PCMjHAvHRt4kt6qAORaSh3AMqgqS_fBs/view?usp=sharing) |
| `checkpoints_131.csv` *(Addendum)* | 20 KB | `—` | Full 131-checkpoint SHA-256 manifest (matches `results/checkpoints.csv`) | [Download](https://drive.google.com/file/d/1M7yOc6A-18sHBJsqFKq9tpR63QGMOFH8/view?usp=sharing) |
<!-- GDRIVE_DIRECT_LINKS_END -->

```bash
mkdir -p "$DOWNLOAD_DIR/unigmr_bundle" "$DOWNLOAD_DIR/unigmr_addendum"
gdown --folder "https://drive.google.com/drive/folders/1sIk8akwI35MIrdamGIOT8HmCSF_se4PT" -O "$DOWNLOAD_DIR/unigmr_bundle"
gdown --folder "https://drive.google.com/drive/folders/16l8MLx1Qo_RjLy4kweBSwAEuuHoZ1Qob" -O "$DOWNLOAD_DIR/unigmr_addendum"

(
  set -e
  cd "$DOWNLOAD_DIR/unigmr_bundle"
  sha256sum --check SHA256SUMS
  for archive in unigmr-*.tar.zst; do
    tar --zstd -xf "$archive" -C "$UNIGMR_ASSETS"
  done
  cd "$DOWNLOAD_DIR/unigmr_addendum"
  sha256sum --check SHA256SUMS
  tar --zstd -xf unigmr-checkpoints-saqd-8bb-addendum-20261209.tar.zst -C "$UNIGMR_ASSETS"
)
```

### 2.3 Optional — Full QV-M²-GMR Training Feature Bank (For Retraining Table 3(a) from Scratch)

Section 2.2 already includes everything needed to **test and verify Table 3(a)**. To **retrain QV-M²-GMR from scratch**, download the 12,562-clip feature bank from [**`UniGMR_QVM2_GMR_Dataset_20261124`**](https://drive.google.com/drive/folders/1hC7QfyjQDTy9A9ma_DtsCHSGL8738XzS):

```bash
REPO_ROOT="$PWD"
mkdir -p "$DOWNLOAD_DIR/qvm2_full_train"
gdown --folder "https://drive.google.com/drive/folders/1hC7QfyjQDTy9A9ma_DtsCHSGL8738XzS" -O "$DOWNLOAD_DIR/qvm2_full_train"

(
  set -e
  cd "$DOWNLOAD_DIR/qvm2_full_train"
  sha256sum --check QVM2_GMR_SHA256SUMS
  for archive in UniGMR_qvm2_*.tar.zst; do
    tar --zstd -xf "$archive" -C "$REPO_ROOT"
  done
)
```

*(See [docs/qvm2_data.md](docs/qvm2_data.md) for dataset construction details.)*

---

## 3. Quick Verification and Full Testing

Run checkpoint integrity verification and live GPU testing across all main-paper and supplementary tables:

```bash
# 1. Verify all 131 checkpoints and 8 Soccer-GMR data splits (add --sha256 for full hash check)
./reproduce.sh verify --sha256

# 2. Live GPU testing & verification for Soccer-GMR, QV-M^2-GMR, FlashVTG & MLLM tables:
#    (--tables mapping: 1=Table 1, 2=Table 3(b)+MLLMs, 3=Table 2(a), 4=Fig. 3(b)/Supp. GEQ, 5=Supp. Query Styles, 6=Table 3(a))
./reproduce.sh main-tables --tables 1 2 3 4 5 6 \
  --devices cuda:0 cuda:1 --jobs-per-device 4 \
  --output runs/verify_paper --verify --save-results
# (Single GPU: --devices cuda:0 --jobs-per-device 2; add --skip-latency to skip latency benchmarks.)

# 3. Live GPU testing & verification for Table 2(b), Fig. 3(a) (8-BB -SA+QD) & Supplementary Diagnostics:
./reproduce.sh appendix-tables \
  --main-preds runs/verify_paper \
  --devices cuda:0 cuda:1 --jobs-per-device 4 \
  --output runs/verify_appendix --verify --save-results
```

### Paper-to-Command Quick Map

| Paper Element | Scope & Metrics | Testing / Verification Command |
| :--- | :--- | :--- |
| **Table 1** (`tab:main_8backbones`) | Soccer-GMR 8 DETR backbones (`mAP`, `M.AP`, `N-Acc`, `G@1`, `G-AUC`) | `./reproduce.sh main-tables --tables 1 --verify` |
| **Table 2(a)** (`tab:dmma_ablation`) | Stage-1 DMMA $2^3$ component ablation (8-BB macro, unified 200-ep) | `./reproduce.sh main-tables --tables 3 --verify` |
| **Table 2(b)** (`tab:dmma_ablation`) | Foreground supervision vs. differentiation (3-BB macro, `SlotPrec`) | `./reproduce.sh appendix-tables --main-preds runs/verify_paper --verify` |
| **Fig. 3(a)** (`fig:stage_diagnostics`) | Stage-1 multi-moment diagnostics & 8-BB `-SA+QD` (`SlotPrec`, `M.AP`) | `./reproduce.sh appendix-tables --main-preds runs/verify_paper --verify` |
| **Fig. 3(b)** (`fig:stage_diagnostics`) | Stage-2 existence verification (`G@1`, `N-Acc`, 8-BB macro) | `./reproduce.sh main-tables --tables 4 --verify` |
| **Table 3(a)** (`tab:qvm2_main`) | Open-domain QV-M²-GMR 17 video-disjoint splits (`mAP`, `M.AP`, `N-Acc`, `G@1`, `G-AUC`) | `./reproduce.sh qvm2 table4 --verify` *(or `--tables 6`)* |
| **Table 3(b)** (`tab:qvm2_main`) | Non-DETR FlashVTG-GMR frozen Stage-2 transfer (`N-Acc`, `G@1`, `G-AUC`) | `./reproduce.sh flashvtg test --published-head --device cuda:0` |
| **Supplement** (Tables S1–S8) | Capacity controls, 8-BB `-SA+QD`, GEQ/Joint FT, MLLMs, Latency, Query styles | `./reproduce.sh main-tables --tables 2 4 5 --verify` + `appendix-tables` |

---

## 4. Main Paper Results, Testing, and Training

### Table 1: Soccer-GMR 8-Backbone Main Comparison

Evaluates `Baseline`, `+ DMMA`, and `UniGMR` across 8 DETR backbones (`moment_detr`, `qd_detr`, `cg_detr`, `sim_detr`, `eatr`, `bm_detr`, `bam_detr`, `uvcom`) on **Standard** (1,036 queries) and **Full-Decodable** (2,970 queries):

| Split | Method | mAP ↑ | M.AP ↑ | N-Acc ↑ | G@1 ↑ | G-AUC ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Standard | Baseline | 14.84 | 16.19 | 33.28 | 25.89 | 35.39 |
| Standard | + DMMA | **17.78** | **19.36** | 38.16 | 29.50 | 36.98 |
| Standard | **UniGMR** | **17.78** (+2.94) | **19.36** (+3.18) | **42.78** (+9.50) | **31.63** (+5.74) | **36.99** (+1.60) |
| Full-Decodable | Baseline | 13.17 | 12.07 | 33.92 | 25.26 | 33.85 |
| Full-Decodable | + DMMA | **16.38** | **15.23** | 41.05 | 29.63 | 35.68 |
| Full-Decodable | **UniGMR** | **16.38** (+3.22) | **15.23** (+3.16) | **45.27** (+11.35) | **31.54** (+6.28) | **35.83** (+1.98) |

**Testing & Single-Backbone Inference:**
```bash
# Reproduce and verify full Table 1 (all 8 backbones × 3 methods × 2 splits):
./reproduce.sh main-tables --tables 1 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify

# Test a single backbone (e.g. BAM-DETR) on Standard & Full-Decodable:
./reproduce.sh infer --backbone bam_detr --method unigmr --split val test_standard test_full --device cuda:0
```

**Training from Scratch (Stage 1 → Stage 2 → Fusion):**
```bash
# Stage 1: Train Baseline or +DMMA (repeat for any of the 8 backbones)
./reproduce.sh train --backbone bam_detr --method baseline --device cuda:0 --output runs/retrain
./reproduce.sh train --backbone bam_detr --method dmma     --device cuda:0 --output runs/retrain
# (Sim-DETR uses its matched 400-epoch schedule via train-official-recipe:)
./reproduce.sh train-official-recipe --backbone sim_detr   --device cuda:0 --output runs/retrain_official

# Stage 2: Freeze Stage 1 and train decoupled GEQ
./reproduce.sh train --backbone bam_detr --method dmma-geq \
  --stage1-checkpoint runs/retrain/bam_detr/dmma/best.pt --device cuda:0 --output runs/retrain

# Evaluate your freshly trained Stage-1 + Stage-2 pair:
./reproduce.sh infer --backbone bam_detr --method unigmr \
  --stage1-checkpoint runs/retrain/bam_detr/dmma/best.pt \
  --geq-checkpoint runs/retrain/bam_detr/dmma_geq/best_head.pt --device cuda:0
```

---

### Table 2: Stage-1 DMMA Ablation on Soccer-GMR

#### Table 2(a): Component Ablation (8-Backbone Macro, Unified 200-ep)

| RTR | DQR | GSD | Std mAP ↑ | Std M.AP ↑ | Full mAP ↑ | Full M.AP ↑ | >Base (16 settings) |
| :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| -- | -- | -- | 14.84 | 16.19 | 13.17 | 12.07 | -- |
| -- | ✓ | ✓ | 14.80 | 16.23 | 13.19 | 11.97 | 7/16 |
| ✓ | -- | -- | 15.74 | 16.24 | 14.25 | 12.65 | 9/16 |
| ✓ | ✓ | -- | 16.19 | 16.15 | 15.12 | 13.57 | 12/16 |
| ✓ | -- | ✓ | 15.79 | 17.17 | 14.40 | 13.44 | 8/16 |
| ✓ | ✓ | ✓ | **17.64** | **19.18** | **16.38** | **14.95** | **15/16** |

#### Table 2(b): Foreground Supervision vs. Differentiation (3-Backbone Macro: M-DETR, QD, BAM)

| Method | Std mAP ↑ | Std M.AP ↑ | Std SlotPrec ↑ | Full mAP ↑ | Full M.AP ↑ | Full SlotPrec ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 14.46 | 14.90 | 17.67 | 12.57 | 10.91 | 15.89 |
| Native $\mathcal{L}_{\text{bind}}$ | 17.46 | 17.06 | **21.46** | 15.54 | 13.77 | 19.03 |
| **Full DMMA** | **17.96** | **19.04** | 21.14 | **16.65** | **14.23** | **19.69** |

**Testing & Training:**
```bash
# Test Table 2(a) (A=RTR, B=GSD, C=DQR):
./reproduce.sh main-tables --tables 3 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify

# Test Table 2(b) (and full capacity controls in Supplement Table S2):
./reproduce.sh appendix-tables --main-preds runs/verify_paper --devices cuda:0 --verify

# Train Table 2(a) component variants (abc-none, abc-A, abc-B, abc-C, abc-AB, abc-AC, abc-BC, abc-ABC):
./reproduce.sh train --backbone cg_detr --method abc-AC --device cuda:0 --output runs/retrain_abc

# Train Table 2(b) Native L_bind & capacity controls (mlp_adapter | rtr_noloss | dmma_noloss | baseline_native_lbind):
./reproduce.sh train-capacity-ablation --backbone moment_detr --variant baseline_native_lbind --device cuda:0
```

---

### Fig. 3: Bottleneck Diagnostics on Full-Decodable Soccer-GMR (8-Backbone Macro)

#### Fig. 3(a): Stage-1 Multi-Moment Localization (`SlotPrec` & `M.AP`)

| Method (8-BB Macro, Full-Decodable) | Act. Slots | SlotPrec ↑ | BgMiss ↓ | M.AP ↑ | Oracle No-Bg ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base | 4.16 | 16.49 | 79.69 | 12.07 | 21.06 |
| `-SA+QD` | 6.84 | 12.92 | 81.30 | 12.18 | 22.17 |
| **+DMMA (Full)** | 4.28 | **19.23** | **76.36** | **15.23** | **25.86** |

#### Fig. 3(b): Stage-2 Verification & Null-Set Rejection (`G@1` & `N-Acc`)

| Method (8-BB Macro, Full-Decodable) | G@1 ↑ | N-Acc ↑ | G-AUC ↑ |
| :--- | ---: | ---: | ---: |
| Base | 25.26 | 33.92 | 33.85 |
| B+GEQ (`Baseline + GEQ`) | 27.60 | 39.42 | 34.00 |
| +DMMA (Stage 1) | 29.63 | 41.05 | 35.68 |
| **UniGMR** | **31.54** | **45.27** | **35.83** |

**Testing & Training:**
```bash
# Test Fig. 3(a) (full 8-backbone -SA+QD & Stage-1 oracle diagnostics):
./reproduce.sh appendix-tables --main-preds runs/verify_paper --devices cuda:0 cuda:1 --jobs-per-device 4 --verify

# Test Fig. 3(b) (Stage-2 GEQ, fusion, and Joint FT ablation):
./reproduce.sh main-tables --tables 4 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify

# Train Fig. 3(a) -SA+QD baseline across any of the 8 DETR backbones:
./reproduce.sh train-sa-qd --backbone moment_detr --device cuda:0 --eval-after-train

# Train Fig. 3(b) Baseline+GEQ and Joint FT controls:
./reproduce.sh train --backbone moment_detr --method baseline-geq --device cuda:0 --output runs/retrain
./reproduce.sh train --backbone moment_detr --method joint-ft     --device cuda:0 --output runs/retrain
```

---

### Table 3: Generalization Beyond Soccer-GMR DETR Backbones

#### Table 3(a): Open-Domain QV-M²-GMR (17 Video-Disjoint ID/OOD Splits, `UniGMR` with $\Delta$ over Baseline)

| Model | mAP ↑ | M.AP ↑ | N-Acc ↑ | G@1 (R90) ↑ | G-AUC ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| M-DETR | **16.81** (+0.73) | **13.03** (+0.42) | **85.28** (+3.03) | **50.96** (+1.16) | **47.79** (+0.61) |
| CG | **28.73** (+0.40) | **24.70** (+0.00) | **89.28** (+3.07) | **55.72** (+1.52) | **52.17** (+1.18) |
| Sim | **33.37** (+1.71) | **28.32** (+0.41) | **90.74** (+1.80) | **57.55** (+1.19) | **54.61** (+1.52) |
| **3-Backbone Macro** | **26.30** (+0.94) | **22.02** (+0.28) | **88.43** (+2.64) | **54.74** (+1.29) | **51.52** (+1.10) |

#### Table 3(b): Non-DETR FlashVTG-GMR Stage-2 Transfer (Soccer-GMR Full-Decodable, Frozen Spans)

| Method | N-Acc ↑ | G@1 ↑ | G-AUC ↑ |
| :--- | ---: | ---: | ---: |
| Baseline | 43.16 | 31.97 | 36.31 |
| **+ Stage-2** | **44.43** (+1.27) | **32.29** (+0.32) | **36.64** (+0.33) |

**Testing & Training:**
```bash
# Test Table 3(a) (QV-M^2-GMR 17 video-disjoint splits):
./reproduce.sh qvm2 table4 --devices cuda:0 cuda:1 --jobs-per-device 3 --verify
# (Or via unified runner: ./reproduce.sh main-tables --tables 6 --verify)

# Train Table 3(a) from scratch (requires Section 2.3 QV-M^2-GMR full training feature bank):
./reproduce.sh qvm2 stage1 --exp-root runs/qvm2_gmr --backbone moment_detr --method baseline --device cuda:0
./reproduce.sh qvm2 stage1 --exp-root runs/qvm2_gmr --backbone moment_detr --method dmma     --device cuda:0
./reproduce.sh qvm2 stage2 --exp-root runs/qvm2_gmr --backbone moment_detr --method dmma     --device cuda:0

# Test Table 3(b) (FlashVTG-GMR + frozen Stage-2 GEQ):
./reproduce.sh flashvtg prepare --output runs/flashvtg_eval
./reproduce.sh flashvtg test --published-head --device cuda:0 --output runs/flashvtg_eval

# Train Table 3(b) FlashVTG-GMR frozen Stage-2 GEQ from scratch:
./reproduce.sh flashvtg all --device cuda:0 --output runs/retrain_flashvtg
```

---

## 5. Supplementary Material Reproduction

All supplementary analyses and extended tables are reproduced from the same archived checkpoints:

| Supplementary Section / Table | Content | Command |
| :--- | :--- | :--- |
| **Sec. B (Table S2)** | Capacity-matched controls (`MLP Adapter`, `RTR/DMMA w/o L_bind`, `Native L_bind`, 3-BB) | `./reproduce.sh appendix-tables --main-preds runs/verify_paper --verify` |
| **Sec. B (Table S3)** | Full 8-BB active-slot 3-way decomposition, `-SA+QD` (+NMS), oracle audit | `./reproduce.sh appendix-tables --main-preds runs/verify_paper --verify` |
| **Sec. C (Table S4)** | Stage-2 GEQ, standalone GEQ, Platt calibration, fusion & Joint FT (Std & Full) | `./reproduce.sh main-tables --tables 4 --verify` + `appendix-tables` |
| **Sec. D (Tables S5–S6)** | Extended Video MLLMs (Standard & Full-Decodable) + RTX 3090 latency breakdown | `./reproduce.sh main-tables --tables 2 --verify` + `./reproduce.sh latency --backbone bam_detr --device cuda:0` |
| **Sec. E (Table S7)** | Zero-shot query-style robustness across 5 styles (Original, Question, Noun Phr., Keyword, Verbose) | `./reproduce.sh main-tables --tables 5 --verify` |
| **Sec. E (Table S8)** | QV-M²-GMR 5-tier ID/OOD negative-sampling breakdown (17 splits) | `./reproduce.sh qvm2 table4 --verify` (`table4_per_split.csv`) |

---

## 6. Complete Training from Scratch (All 131 Checkpoints)

Every checkpoint in [results/checkpoints.csv](results/checkpoints.csv) can be trained from scratch on pre-extracted features:

```bash
# (A) Soccer-GMR Main Stage 1 (8 backbones × {baseline, dmma}; Sim-DETR official 400-ep recipe)
for bb in moment_detr qd_detr cg_detr eatr bm_detr bam_detr uvcom; do
  ./reproduce.sh train --backbone "$bb" --method baseline --device cuda:0 --output runs/retrain
  ./reproduce.sh train --backbone "$bb" --method dmma     --device cuda:0 --output runs/retrain
done
./reproduce.sh train --backbone sim_detr --method baseline --device cuda:0 --output runs/retrain
./reproduce.sh train-official-recipe --backbone sim_detr   --device cuda:0 --output runs/retrain_official

# (B) Soccer-GMR Stage 2 (Frozen GEQ on Baseline / +DMMA, and End-to-End Joint FT control)
for bb in moment_detr qd_detr cg_detr sim_detr eatr bm_detr bam_detr uvcom; do
  ./reproduce.sh train --backbone "$bb" --method baseline-geq --device cuda:0 --output runs/retrain
  ./reproduce.sh train --backbone "$bb" --method dmma-geq     --device cuda:0 --output runs/retrain
  ./reproduce.sh train --backbone "$bb" --method joint-ft     --device cuda:0 --output runs/retrain
done

# (C) Stage-1 DMMA 2^3 Component Ablation (Table 2(a): 8 backbones × {none, A, B, C, AB, AC, BC} + sim_detr ABC)
for bb in moment_detr qd_detr cg_detr sim_detr eatr bm_detr bam_detr uvcom; do
  for m in abc-none abc-A abc-B abc-C abc-AB abc-AC abc-BC; do
    ./reproduce.sh train --backbone "$bb" --method "$m" --device cuda:0 --output runs/retrain_abc
  done
done
./reproduce.sh train --backbone sim_detr --method abc-ABC --device cuda:0 --output runs/retrain_abc

# (D) Capacity vs. L_bind Decoupling Controls (Table 2(b) & Supp. Table S2: 3 backbones × 4 variants)
for bb in moment_detr qd_detr bam_detr; do
  for v in mlp_adapter rtr_noloss dmma_noloss baseline_native_lbind; do
    ./reproduce.sh train-capacity-ablation --backbone "$bb" --variant "$v" --device cuda:0
  done
done

# (E) -SA+QD Multi-Moment Baseline Diagnostics (Fig. 3(a) & Supp. Table S3: all 8 backbones)
for bb in moment_detr qd_detr cg_detr sim_detr eatr bm_detr bam_detr uvcom; do
  ./reproduce.sh train-sa-qd --backbone "$bb" --device cuda:0 --eval-after-train
done

# (F) Open-Domain QV-M^2-GMR Stage 1 & Stage 2 (Table 3(a): 3 backbones × {baseline, dmma})
for bb in moment_detr cg_detr sim_detr; do
  ./reproduce.sh qvm2 stage1 --exp-root runs/qvm2_gmr --backbone "$bb" --method baseline --device cuda:0
  ./reproduce.sh qvm2 stage1 --exp-root runs/qvm2_gmr --backbone "$bb" --method dmma     --device cuda:0
  ./reproduce.sh qvm2 stage2 --exp-root runs/qvm2_gmr --backbone "$bb" --method baseline --device cuda:0
  ./reproduce.sh qvm2 stage2 --exp-root runs/qvm2_gmr --backbone "$bb" --method dmma     --device cuda:0
done

# (G) Non-DETR FlashVTG-GMR Frozen Stage-2 GEQ (Table 3(b))
./reproduce.sh flashvtg all --device cuda:0 --output runs/retrain_flashvtg
```

---

## 7. Repository Layout and Script Index

```text
UNIGMR_ASSETS/                                      # Defaults to repository root
├── checkpoints/                                    # 131 verified checkpoints
│   ├── baseline_original/<bb>/                     # Matched Baseline checkpoints (8)
│   ├── baseline_geq_auroc/<bb>/best_head.pt        # Frozen Baseline+GEQ heads (8)
│   ├── dmma_main/<bb>/best.pt                      # Main Stage-1 +DMMA checkpoints (8)
│   ├── dmma_geq_auroc/<bb>/best_head.pt            # Frozen DMMA+GEQ heads (8)
│   ├── dmma_joint_ft/<bb>/best.pt                  # End-to-End Joint FT checkpoints (8)
│   ├── dmma_abc/{none,A,B,C,AB,AC,BC,ABC}/         # DMMA 2^3 ablation checkpoints (57)
│   ├── ablation_capacity_lbind/<variant>/<bb>/     # Table 2(b) & Supp. capacity/L_bind controls (12)
│   ├── ablation_sa_qd/<bb>/best.pt                 # Fig. 3(a) 8-backbone -SA+QD checkpoints (8)
│   ├── qvm2/{stage1,stage2}/<bb>/<m>/best.pt       # Table 3(a) QV-M^2-GMR checkpoints (12)
│   └── flashvtg/{baseline.ckpt,best_auroc.pt}      # Table 3(b) FlashVTG-GMR checkpoints (2)
├── fusion/<bb>.json                                # Validation-fitted local-global fusion weights (8, in Git)
├── configs/                                        # Stage-1, Stage-2, ABC, Joint FT, official & FlashVTG configs (in Git)
├── data/
│   ├── labels/                                     # Soccer-GMR train/val/test/query-style labels (GitHub Release)
│   ├── SoccerGMR_release_data_20261113/            # Pre-extracted CLIP, SlowFast & text features (GitHub Release)
│   └── qvm2_gmr/                                   # Table 3(a) 17-split annotations & eval features (Google Drive)
├── recorded/video_mllm/                            # Archived 4B Video MLLM prediction shards (Google Drive)
├── repro/                                          # Unified training, testing & verification scripts (in Git)
├── src/soccergmr/                                  # Core UniGMR package (DMMA, GEQ, backbones, metrics)
├── docs/CHECKPOINT_PATH_INDEX.md                   # Full checkpoint-to-table index (in Git)
└── results/
    ├── main_tables/                                # Verified main/extended summaries (MD, CSV, JSON, in Git)
    ├── appendix_tables/                            # Verified diagnostic & ablation tables (CSV, JSON, in Git)
    ├── checkpoints.csv                             # SHA-256 & byte manifest for all 131 checkpoints (in Git)
    ├── table_methods.csv                           # Main & 2^3 ablation checkpoint routing (in Git)
    └── table_ablation_extra.csv                    # Capacity & -SA+QD ablation checkpoint routing (in Git)
```

### Script Index

| Script | Example Command | Purpose |
| :--- | :--- | :--- |
| [setup_environment.sh](setup_environment.sh) | `./setup_environment.sh --online` | Install pinned Python/PyTorch environment in `.venv` |
| [verify.py](repro/verify.py) | `./reproduce.sh verify --sha256` | Verify SHA-256 hashes of all 131 checkpoints and 8 data splits |
| [main_tables.py](repro/main_tables.py) | `./reproduce.sh main-tables --tables 1 2 3 4 5 6 --verify` | Live GPU testing & verification for Tables 1, 2(a), 3(a,b), Fig. 3(b) & Supp. |
| [appendix_tables.py](repro/appendix_tables.py) | `./reproduce.sh appendix-tables --main-preds runs/verify_paper --verify` | Live GPU testing & verification for Table 2(b), Fig. 3(a) & Supp. diagnostics |
| [eval_table4.py](repro/qvm2/eval_table4.py) | `./reproduce.sh qvm2 table4 --verify` | Live evaluation & verification for Table 3(a) (QV-M²-GMR 17 splits) |
| [training.py](repro/training.py) | `./reproduce.sh train --backbone bam_detr --method dmma` | Train Soccer-GMR Stage 1 (`baseline`, `dmma`, `abc-*`), Stage 2 (`baseline-geq`, `dmma-geq`), or `joint-ft` |
| [train_official_recipe.py](repro/train_official_recipe.py) | `./reproduce.sh train-official-recipe --backbone sim_detr` | Train Stage-1 DMMA under per-backbone official schedules (e.g. Sim-DETR 400-ep) |
| [train_capacity_lbind_ablation.py](repro/train_capacity_lbind_ablation.py) | `./reproduce.sh train-capacity-ablation --backbone moment_detr --variant baseline_native_lbind` | Train Table 2(b) & Supp. Table S2 capacity / $\mathcal{L}_{\text{bind}}$ controls |
| [train_sa_qd_ablation.py](repro/train_sa_qd_ablation.py) | `./reproduce.sh train-sa-qd --backbone moment_detr --eval-after-train` | Train Fig. 3(a) & Supp. Table S3 `-SA+QD` multi-moment ablation |
| [inference.py](repro/inference.py) | `./reproduce.sh infer --backbone bam_detr --method unigmr` | Single-backbone checkpoint testing and metric scoring on Soccer-GMR |
| [flashvtg.py](repro/flashvtg.py) | `./reproduce.sh flashvtg test --published-head --device cuda:0` | Test or retrain Table 3(b) non-DETR FlashVTG-GMR + frozen Stage-2 GEQ |
| [mllm.py](repro/mllm.py) | `./reproduce.sh mllm --model all --split standard` | Score archived 4B Video MLLM prediction shards (Supp. Table S5) |
| [latency.py](repro/latency.py) | `./reproduce.sh latency --backbone bam_detr --device cuda:0` | Single-GPU latency & parameter benchmark (Supp. Table S6) |
| [features.py](repro/features.py) | `./reproduce.sh features --help` | Optional raw-video CLIP/SlowFast feature extraction |

---

## Citation

If you find UniGMR useful in your research, please cite:

```bibtex
@article{unigmr,
  title     = {UniGMR: Unified Multi-Moment Modeling and Existence Decoupling for Generalized Moment Retrieval},
  year      = {2026}
}
```

## License

UniGMR code is released under the [MIT License](LICENSE). Vendored backbones, FlashVTG-GMR, and feature extraction utilities retain their respective upstream licenses ([FlashVTG notices](code/flashvtg_gmr_upstream/UPSTREAM.md), [Lighthouse/CLIP notices](code/feature_extraction/UPSTREAM.md)).
