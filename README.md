<div align="center">

# UniGMR

**Unified Existence Decoupling and Query Decollapsing for Generalized Moment Retrieval**

*Complete Reproduction, Verification, and Retraining Guide for All Main-Paper Tables (Tables 1–6) and Appendix Ablations*

[1. Environment](#1-environment-setup) · [2. Datasets & Checkpoints](#2-datasets-and-checkpoints-download) · [3. Quick Verify & Reproduce](#3-verify-and-reproduce-tables-16-and-appendix) · [4. Per-Table Results](#4-per-table-summary-verified-values) · [5. Retraining (131/131)](#5-retraining-from-scratch-all-131131-checkpoints) · [6. Directory Layout](#6-asset-directory-layout) · [7. Script Index](#7-script-index)

<img src="assets/fig2_unigmr_framework.png" width="900" alt="UniGMR architecture showing Stage-1 DMMA, frozen Stage-2 GEQ, and local-global fusion">

</div>

## Overview

**UniGMR** is a lightweight two-stage plug-in framework for Generalized Moment Retrieval (GMR) across null-set ($n^*{=}0$), single-moment ($n^*{=}1$), and multi-moment ($n^*{>}1$) queries:

1. **Stage 1 — Decollapsing Multi-Moment Adapter (DMMA)** ([interlayer_bind.py](src/soccergmr/modules/interlayer_bind.py)): inserted at the first decoder interlayer boundary ($H^{(1)} \mapsto \widetilde{H}^{(1)}$), combining foreground-anchored query-aware temporal re-binding (**RTR / $\mathcal{L}_{\text{bind}}$**), dominant-query regularization (**DQR**), and gradient-isolated slot differentiation (**GSD**).
2. **Stage 2 — Decoupled Global Event Query (GEQ) & Local–Global Fusion** ([geq.py](src/soccergmr/geq.py), [fusion/](fusion/)): strictly freezes Stage 1 to guarantee zero localization degradation, trains a progressive global presence query over text tokens and multi-layer encoder memories, and fuses global and local existence logits via validation-fitted non-negative $L_2$ logistic regression ($C=0.01$, $w_{\text{dmma}}, w_{\text{geq}} \ge 0$).

### Reproducibility Highlights
- **131 / 131 Validation-Selected Checkpoints**: Every checkpoint across all main-paper tables and all appendix ablation & mechanism tables (including full 8-backbone `-SA+QD` diagnostics) is strictly validation-selected (`test_used = False`) and indexed by SHA-256 in [results/checkpoints.csv](results/checkpoints.csv).
- **100% Live GPU Verification**: Every discriminative cell in **Tables 1–6** (**415 / 415 cells PASS**, `max_diff <= 0.01`) and **Appendix Tables 8, 9, 12–18** (**12 / 12 anchor checks PASS**) is reproduced from scratch by live GPU inference directly from `checkpoints/`.
- **100% Retrainable & Feature-Only**: Contains standalone training scripts for all **131 / 131 checkpoints** using pre-extracted CLIP/SlowFast `.npz` features (zero raw `.mp4` videos required).
- Full checkpoint-to-table index: [docs/CHECKPOINT_PATH_INDEX.md](docs/CHECKPOINT_PATH_INDEX.md) · Method routing: [results/table_methods.csv](results/table_methods.csv) & [results/table_ablation_extra.csv](results/table_ablation_extra.csv).

---

## 1. Environment Setup

The reference environment targets Linux `x86_64`, Python `3.10`, PyTorch `2.6`, torchvision `0.21`, and CUDA `12.4`.

```bash
git clone -b paper-reproduction https://github.com/chinagalaxy2002/UniGMR.git
cd UniGMR

# Fresh GitHub clone (installs pinned versions into .venv):
./setup_environment.sh --online
# Or from a local offline transfer bundle containing .runtime/:
./setup_environment.sh --offline
```

- `reproduce.sh` automatically uses `.venv/bin/python`. To use an existing Python environment instead, set `export SOCCERGMR_PYTHON=/path/to/python`.
- Installing `gdown` (`pip install gdown`) and `zstd` (`apt install zstd` or `conda install zstd`) enables command-line downloads and extraction below.
- See [environment/README.md](environment/README.md) and [environment/requirements-linux-x86_64-cu124.lock](environment/requirements-linux-x86_64-cu124.lock) for exact package pins.

---

## 2. Datasets and Checkpoints Download

All large assets extract into a single asset root `UNIGMR_ASSETS` (defaults to the repository root if unset). No raw `.mp4` videos or external LLM weights are required.

```bash
export UNIGMR_ASSETS="$PWD"          # or any separate directory outside the git checkout
DOWNLOAD_DIR="$PWD/../unigmr_downloads"
mkdir -p "$UNIGMR_ASSETS" "$DOWNLOAD_DIR"
```

### Asset Sources Summary

| Asset Bundle | Covers | Hosting & Link |
| :--- | :--- | :--- |
| **Soccer-GMR Labels & Features** (`unigmr-data-*.tar.zst`, ~2.05 GiB) | Tables 1–5, Appendix Tables 8–18, 22 (Standard, Full-Decodable & 4 query styles) | [GitHub Release `icme-reproduction-20261121.2`](https://github.com/chinagalaxy2002/UniGMR/releases/tag/icme-reproduction-20261121.2) |
| **All 127 Checkpoints + QV-M² Eval + 4B MLLM Shards** (~8.8 GiB, 9 archives) | All Main Tables 1–6 & Appendix Tables 8–22 (live verification & inference) | [Google Drive: `UniGMR_Reproduction_20261204`](https://drive.google.com/drive/folders/1sIk8akwI35MIrdamGIOT8HmCSF_se4PT) |
| **QV-M²-GMR Full 12,562-Clip Training Bank** (~5.7 GiB, optional) | Retraining Table 6 QV-M²-GMR Stage 1 / Stage 2 from scratch | [Google Drive: `UniGMR_QVM2_GMR_Dataset_20261124`](https://drive.google.com/drive/folders/1hC7QfyjQDTy9A9ma_DtsCHSGL8738XzS) |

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

*(Without `gh`, download the five files directly from [GitHub Release `icme-reproduction-20261121.2`](https://github.com/chinagalaxy2002/UniGMR/releases/tag/icme-reproduction-20261121.2). Optional raw-video feature extraction instructions are in [docs/features.md](docs/features.md).)*

### 2.2 Checkpoints, QV-M²-GMR Eval Suite & MLLM Shards (Google Drive)

Download the full bundle folder [**`UniGMR_Reproduction_20261204`**](https://drive.google.com/drive/folders/1sIk8akwI35MIrdamGIOT8HmCSF_se4PT) (all **127 active checkpoints**, QV-M²-GMR 17-split eval data, and 4B MLLM prediction shards — no LLM weights included):

<!-- GDRIVE_DIRECT_LINKS_START -->
| File | Size | SHA-256 (prefix) | Contents | Direct Link |
| :--- | ---: | :--- | :--- | :--- |
| `unigmr-checkpoints-main-baseline-20261204.tar.zst` | 944 MiB | `ede784cd69a2` | 16 Baseline & Baseline+GEQ checkpoints (Tables 1, 3, 4, 5, 11–17) | [Download](https://drive.google.com/file/d/1BNzefaB01dP4qvoYRP_1xk5frzyXHx5i/view?usp=sharing) |
| `unigmr-checkpoints-main-dmma-20261204.tar.zst` | 1.14 GiB | `babc73092ca3` | 18 +DMMA, DMMA+GEQ & FlashVTG checkpoints (Tables 1, 2, 4, 5, 8–18, 22) | [Download](https://drive.google.com/file/d/1spDknf_uld1lflq4qDow3bU2omQFLL6m/view?usp=sharing) |
| `unigmr-checkpoints-main-jointft-20261204.tar.zst` | 1.12 GiB | `eb6dcf9d31b8` | 8 UniGMR Joint FT checkpoints (Tables 4, 15, 16) | [Download](https://drive.google.com/file/d/1DEVTVvpN87oyKRu2h45oEnA_sbsoBDvs/view?usp=sharing) |
| `unigmr-checkpoints-dmma-abc-part1-20261204.tar.zst` | 1.32 GiB | `a78881088252` | 32 DMMA $2^3$ ablation checkpoints: `none, A, B, C` (Tables 3, 11) | [Download](https://drive.google.com/file/d/163gczB31ykdy3Zjym0-PqU9-kFhOy6bG/view?usp=sharing) |
| `unigmr-checkpoints-dmma-abc-part2-20261204.tar.zst` | 1.15 GiB | `d65dc48b31e6` | 25 DMMA $2^3$ ablation checkpoints: `AB, AC, BC, ABC/sim` (Tables 3, 11) | [Download](https://drive.google.com/file/d/1Szu9T43q2leaEwSjb7d6qd3XLDbTk-yF/view?usp=sharing) |
| `unigmr-checkpoints-appendix-ablations-20261204.tar.zst` | 1.53 GiB | `c1f12339428f` | 16 appendix mechanism & capacity checkpoints (Tables 12, 13, Fig. 3) | [Download](https://drive.google.com/file/d/1yVlgdbdJ_4SXy9IYHb445RDkzLCpAA3B/view?usp=sharing) |
| `unigmr-checkpoints-qvm2-20261127.tar.zst` | 492 MiB | `c4b66bb1515d` | 12 QV-M²-GMR checkpoints (Tables 6, 17c, 19, 21) | [Download](https://drive.google.com/file/d/1vhCrRGJl4S4A_VDSukcoCBUcx-8jBZmE/view?usp=sharing) |
| `unigmr-data-qvm2-table4-eval-20261127.tar.zst` | 1.14 GiB | `83072347339d` | QV-M²-GMR Table 6 17-split eval data (`data/qvm2_gmr/`) | [Download](https://drive.google.com/file/d/1V7loZaaBt76sj3bH7RVvVAT_0OelVBE1/view?usp=sharing) |
| `unigmr-recorded-mllm-table5-20261127.tar.zst` | 14.3 MiB | `81717a2fbcdc` | 4B Video MLLM prediction shards (`recorded/video_mllm/`, no LLM weights) | [Download](https://drive.google.com/file/d/1QRh7_3vSNb8-9TIt0_HDUfgMt2VB5hel/view?usp=sharing) |
| `SHA256SUMS` | 1.0 KB | `—` | Archive SHA-256 checksums (all 9 `.tar.zst` bundles) | [Download](https://drive.google.com/file/d/1ELQvHREV6RTqVAWSG0_3kmajwD8L32CY/view?usp=sharing) |
| `checkpoints.csv` | 20 KB | `—` | Per-checkpoint SHA-256 manifest (all 127 active weights) | [Download](https://drive.google.com/file/d/1Dsv0Xr0pnZ6SdXoxVezfPDUFfZ7IMacj/view?usp=sharing) |
<!-- GDRIVE_DIRECT_LINKS_END -->

```bash
# Option 1: Download the entire Google Drive folder via gdown
mkdir -p "$DOWNLOAD_DIR/unigmr_bundle"
gdown --folder "https://drive.google.com/drive/folders/1sIk8akwI35MIrdamGIOT8HmCSF_se4PT" -O "$DOWNLOAD_DIR/unigmr_bundle"

# Option 2: Verify SHA-256 checksums and extract into UNIGMR_ASSETS:
(
  set -e
  cd "$DOWNLOAD_DIR/unigmr_bundle"
  sha256sum --check SHA256SUMS
  for archive in unigmr-*.tar.zst; do
    tar --zstd -xf "$archive" -C "$UNIGMR_ASSETS"
  done
)
```

### 2.3 Optional — Full QV-M²-GMR Training Feature Bank (For Retraining Table 6 from Scratch)

To **evaluate and reproduce Table 6 from the archived checkpoints**, Section 2.2 (`data/qvm2_gmr/`) is already sufficient. To **retrain QV-M²-GMR Stage 1 / Stage 2 from scratch**, download the 12,562-clip pre-extracted feature bank from [**`UniGMR_QVM2_GMR_Dataset_20261124`**](https://drive.google.com/drive/folders/1hC7QfyjQDTy9A9ma_DtsCHSGL8738XzS):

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

*(See [docs/qvm2_data.md](docs/qvm2_data.md) for dataset construction details.)*

---

## 3. Verify and Reproduce Tables 1–6 and Appendix

Once assets are extracted under `UNIGMR_ASSETS`, verify all 131 checkpoints (127 from the 20261204 Drive snapshot + 4 additional `-SA+QD` checkpoints retrainable via `./reproduce.sh train-sa-qd`) and run full live GPU inference & cell-by-cell verification:

```bash
# 1. Verify all 131 active checkpoints and 8 Soccer-GMR splits (add --sha256 for full hash check)
./reproduce.sh verify --sha256

# 2. Fresh live GPU inference & verification for ALL 6 main-paper tables (4 workers/GPU):
./reproduce.sh main-tables --tables 1 2 3 4 5 6 \
  --devices cuda:0 cuda:1 --jobs-per-device 4 \
  --output runs/verify_paper --verify --save-results
# (Single GPU: --devices cuda:0 --jobs-per-device 2; add --skip-latency to skip Table 2 timing benchmarks.)

# 3. Fresh live GPU inference & verification for Appendix Tables 8, 9, 12, 13(a), 14-18:
./reproduce.sh appendix-tables \
  --main-preds runs/verify_paper \
  --devices cuda:0 cuda:1 --jobs-per-device 4 \
  --output runs/verify_appendix --verify --save-results
```

### Verified Paper Table Map

| Paper Table | Benchmark & Scope | Checkpoints | Live Verification | Verified Outputs |
| :--- | :--- | :--- | :---: | :--- |
| **Table 1** (`tab:main_8backbones`) | Soccer-GMR 8 DETR backbones × 3 methods + Macro (Std & Full) | `checkpoints/baseline_original/`, `dmma_main/`, `dmma_geq_auroc/`, `fusion/` | **PASS** (270/270, `max_diff=0.0000`) | [table1_main.md](results/main_tables/table1_main.md) · [CSV](results/main_tables/table1_main.csv) |
| **Table 2** (`tab:mllm_comparison`) | Video MLLMs, FlashVTG-GMR (+Stage-2), and DETR+UniGMR (Standard) | `checkpoints/flashvtg/`, `dmma_main/`, `dmma_geq_auroc/`, `recorded/video_mllm/` | **PASS** (18/18, `max_diff=0.0000`) | [table2_mllm_comparison.md](results/main_tables/table2_mllm_comparison.md) · [CSV](results/main_tables/table2_mllm_comparison.csv) |
| **Table 3** (`tab:dmma_abc_ablation`) | Stage-1 DMMA $2^3$ component ablation + Id. Ctrl (unified 200-ep) | `checkpoints/dmma_abc/{none,A,B,C,AB,AC,BC,ABC}/`, `dmma_main/` | **PASS** (36/36, `max_diff=0.0000`) | [table3_dmma_abc.md](results/main_tables/table3_dmma_abc.md) · [CSV](results/main_tables/table3_dmma_abc.csv) |
| **Table 4** (`tab:geq_operating_points`) | Stage-2 GEQ, local–global fusion, and Joint FT ablation (8-BB Macro) | `checkpoints/baseline_geq_auroc/`, `dmma_geq_auroc/`, `dmma_joint_ft/` | **PASS** (36/36, `max_diff=0.0100`) | [table4_geq_ablation.md](results/main_tables/table4_geq_ablation.md) · [CSV](results/main_tables/table4_geq_ablation.csv) |
| **Table 5** (`tab:query_style_robustness`) | Zero-shot query-style robustness on Standard (8-BB Macro, 5 styles) | `checkpoints/baseline_original/`, `dmma_main/`, `dmma_geq_auroc/` | **PASS** (25/25, `max_diff=0.0100`) | [table5_query_style_8bb.md](results/main_tables/table5_query_style_8bb.md) · [CSV](results/main_tables/table5_query_style_8bb.csv) |
| **Table 6** (`tab:qvm2_main`) | Open-domain QV-M²-GMR across 17 video-disjoint ID/OOD splits | `checkpoints/qvm2/{stage1,stage2}/{moment_detr,cg_detr,sim_detr}/` | **PASS** (30/30, `max_diff=0.0000`) | [table6_qvm2.md](results/main_tables/table6_qvm2.md) · [CSV](results/main_tables/table6_qvm2_summary.csv) |
| **Appendix Tables 8, 9, 12–18** | CV sweep, fusion weights, capacity vs $\mathcal{L}_{\text{bind}}$, `-SA+QD`, dedup, Joint FT, Platt, IoU | `checkpoints/ablation_capacity_lbind/`, `ablation_sa_qd/`, main preds | **PASS** (12/12 anchor checks) | [results/appendix_tables/](results/appendix_tables/) |

Machine-readable verification logs: [results/main_tables/README.md](results/main_tables/README.md) · [appendix_verification.json](results/appendix_tables/appendix_verification.json) · Synced LaTeX tables: [results/tables/](results/tables/).

---

## 4. Per-Table Summary (Verified Values)

### Table 1: Soccer-GMR 8-Backbone Main Comparison

Evaluates `Baseline`, `+ DMMA`, and `UniGMR` across 8 DETR backbones (`moment_detr`, `qd_detr`, `cg_detr`, `sim_detr`, `eatr`, `bm_detr`, `bam_detr`, `uvcom`) on **Standard** (1,036 queries) and **Full-Decodable** (2,970 queries).

| Split | Method | mAP ↑ | Multi.AP ↑ | AUROC ↑ | G@1 (R85) ↑ | G-AUC ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Standard | Baseline | 14.84 | 16.19 | 74.81 | 25.89 | 35.39 |
| Standard | + DMMA | **17.78** | **19.36** | 76.18 | 29.50 | 36.98 |
| Standard | **UniGMR** | **17.78** | **19.36** | **76.93** | **31.63** | **36.99** |
| Full-Decodable | Baseline | 13.17 | 12.07 | 80.55 | 25.26 | 33.85 |
| Full-Decodable | + DMMA | **16.38** | **15.23** | 79.70 | 29.63 | 35.68 |
| Full-Decodable | **UniGMR** | **16.38** | **15.23** | **81.87** | **31.54** | **35.83** |

```bash
./reproduce.sh main-tables --tables 1 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify
```

### Table 2: Video MLLM and FlashVTG-GMR Comparison

| Method | Params | AUROC ↑ | mAP ↑ | Provenance |
| :--- | ---: | ---: | ---: | :--- |
| TimeChat-7B | 7,000M | 50.85 | 0.49 | Cited ([Ding et al., 2026]) |
| TRACE-7B | 7,000M | 50.00 | 1.40 | Cited ([Ding et al., 2026]) |
| Qwen3-VL-4B (ZS) / (GRPO) | 4,000M | 47.66 / 53.21 | 2.15 / 2.91 | Cited ([Ding et al., 2026]) |
| VideoJev-4B | 4,000M | 64.18 | 1.98 | Archived shard replay (`recorded/video_mllm/`) |
| Video-ORA-4B | 4,000M | 62.44 | 1.61 | Archived shard replay (`recorded/video_mllm/`) |
| TimeLens2-4B | 4,000M | 58.79 | 1.79 | Archived shard replay (`recorded/video_mllm/`) |
| FlashVTG-GMR / +Stage-2 | 10.60M / 12.71M | 76.49 / 76.77 | **26.29** / **26.29** | Live checkpoint (`checkpoints/flashvtg/`) |
| **BAM+UniGMR (Ours)** | 17.66M | **77.99** | 23.76 | Live checkpoint (Table 1 pair; Full: **82.77 / 22.00**) |

```bash
./reproduce.sh main-tables --tables 2 --skip-latency --devices cuda:0 --verify
```

### Table 3: Stage-1 DMMA Component Ablation

$2^3$ factorial ablation under unified Stage-1 protocol (`bs=8, lr=3e-5, up to 200 ep`; `A = RTR`, `B = GSD`, `C = DQR`, `none = Id. Ctrl`):

| RTR | DQR | GSD | Variant | Std mAP | Std Multi.AP | Full mAP | Full Multi.AP |
| :---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: |
| -- | -- | -- | Baseline (Matched) | 14.84 | 16.19 | 13.17 | 12.07 |
| -- | -- | -- | Id. Ctrl (`bs=8`) | 13.66 | 14.42 | 12.21 | 10.75 |
| -- | ✓ | -- | `dmma_abc/C` | 15.72 | 16.34 | 14.14 | 12.81 |
| -- | -- | ✓ | `dmma_abc/B` | 15.21 | 15.60 | 13.50 | 11.65 |
| -- | ✓ | ✓ | `dmma_abc/BC` | 14.80 | 16.23 | 13.19 | 11.97 |
| ✓ | -- | -- | `dmma_abc/A` | 15.74 | 16.24 | 14.25 | 12.65 |
| ✓ | ✓ | -- | `dmma_abc/AC` | 16.19 | 16.15 | 15.12 | 13.57 |
| ✓ | -- | ✓ | `dmma_abc/AB` | 15.79 | 17.17 | 14.40 | 13.44 |
| ✓ | ✓ | ✓ | Full DMMA (200-ep) | **17.64** | **19.18** | **16.38** | **14.95** |

```bash
./reproduce.sh main-tables --tables 3 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify
```

### Table 4: Stage-2 GEQ, Fusion, and Joint FT Ablation

| Method | Std AUROC | Std G@1 | Std G-AUC | Full AUROC | Full G@1 | Full G-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (GMR) | 74.81 | 25.89 | 35.39 | 80.55 | 25.26 | 33.85 |
| Baseline + GEQ | 75.07 | 28.38 | 35.52 | 81.77 | 27.60 | 34.00 |
| + DMMA (Stage 1) | 76.18 | 29.50 | 36.98 | 79.70 | 29.63 | 35.68 |
| + GEQ (Only) | 76.59 | 30.39 | 36.26 | **82.02** | 30.33 | 35.07 |
| UniGMR (Joint FT) | 76.44 | 30.04 | **37.08** | 81.20 | 29.94 | 35.70 |
| **UniGMR (Ours)** | **76.93** | **31.63** | 36.99 | 81.87 | **31.54** | **35.83** |

```bash
./reproduce.sh main-tables --tables 4 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify
```

### Table 5: Zero-Shot Query-Style Robustness (8-Backbone Macro)

| Style (Len.) | mAP (Δ) | Multi.AP (Δ) | AUROC (Δ) | G@1 (Δ) | G-AUC (Δ) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Original (~7) | **17.78** (+2.94) | **19.36** (+3.18) | **76.93** (+2.12) | **31.63** (+5.74) | **36.99** (+1.60) |
| Question (~9) | **17.39** (+2.55) | **18.08** (+2.43) | **75.44** (+1.13) | **29.33** (+5.41) | **35.30** (+1.00) |
| Noun Phr. (~8) | **17.19** (+2.46) | **18.95** (+2.95) | **75.84** (+1.42) | **28.59** (+4.67) | **35.27** (+0.84) |
| Keyword (~3) | **15.65** (+2.58) | **15.09** (+2.57) | **74.52** (+2.18) | **21.54** (+2.59) | **28.19** (+2.77) |
| Verbose (~28) | **14.03** (+2.82) | **18.01** (+3.02) | 66.60 (-2.26) | **28.45** (+12.78) | **32.40** (+3.01) |

```bash
./reproduce.sh main-tables --tables 5 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify
```

### Table 6: Open-Domain QV-M²-GMR (17 Splits)

| Model / Macro | Method | mAP ↑ | Multi.AP ↑ | AUROC ↑ | R90 G@1 ↑ | G-AUC ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| M-DETR | UniGMR | **16.81** (+0.73) | **13.03** (+0.42) | **94.89** (+0.56) | **50.96** (+1.16) | **47.79** (+0.61) |
| CG | UniGMR | **28.73** (+0.40) | **24.70** (+0.00) | 94.58 (-0.66) | **55.72** (+1.52) | **52.17** (+1.18) |
| Sim | UniGMR | **33.37** (+1.71) | **28.32** (+0.41) | **96.13** (+1.09) | **57.55** (+1.19) | **54.61** (+1.52) |
| **3-Backbone Macro** | **UniGMR** | **26.30** (+0.94) | **22.02** (+0.28) | **95.20** (+0.33) | **54.74** (+1.29) | **51.52** (+1.10) |

```bash
./reproduce.sh main-tables --tables 6 --devices cuda:0 cuda:1 --jobs-per-device 3 --verify
```

### Appendix Ablation & Mechanism Tables

```bash
./reproduce.sh appendix-tables --main-preds runs/verify_paper --devices cuda:0 cuda:1 --jobs-per-device 4 --verify --save-results
```

Reproduces and verifies:
- **Tables 8 & 9**: 5-fold video-grouped CV sweep over $C$ & learned fusion weights
- **Table 12 (`tab_r1`)**: Decoupling $\mathcal{L}_{\text{bind}}$ vs. parameter capacity (`checkpoints/ablation_capacity_lbind/`)
- **Table 13 (`tab_r2`)**: Active-slot 3-way decomposition, `-SA+QD` (`checkpoints/ablation_sa_qd/`), and Stage-1 oracle audit
- **Tables 14–18 (`tab_r3`–`tab_r6`, `tab:supp_geq_full`)**: 8-BB multi-target slot diagnostics, Full-Decodable R85/R90 calibration, Frozen vs. Joint FT, Fair Platt audit, and IoU-aware complementarity.

---

## 5. Retraining from Scratch (All 131/131 Checkpoints)

Every archived checkpoint in this repository can be retrained from scratch using pre-extracted features (zero raw videos needed):

```bash
# 1. Soccer-GMR Main Stage 1 (Baseline, +DMMA, or official per-backbone schedule e.g. Sim-DETR 400-ep)
./reproduce.sh train --backbone moment_detr --method baseline --device cuda:0 --output runs/retrain
./reproduce.sh train --backbone moment_detr --method dmma     --device cuda:0 --output runs/retrain
./reproduce.sh train-official-recipe --backbone sim_detr      --device cuda:0 --output runs/retrain_official

# 2. Soccer-GMR Stage 2 (Frozen GEQ on Baseline / +DMMA, or End-to-End Joint FT)
./reproduce.sh train --backbone moment_detr --method baseline-geq --device cuda:0 --output runs/retrain
./reproduce.sh train --backbone moment_detr --method dmma-geq \
  --stage1-checkpoint runs/retrain/moment_detr/dmma/best.pt --device cuda:0 --output runs/retrain
./reproduce.sh train --backbone moment_detr --method joint-ft     --device cuda:0 --output runs/retrain

# 3. Stage-1 DMMA 2^3 Component Ablation (Table 3 & Appendix Table 11)
./reproduce.sh train --backbone cg_detr --method abc-AC --device cuda:0 --output runs/retrain_abc

# 4. Appendix Table 12 (tab_r1: mlp_adapter | rtr_noloss | dmma_noloss | baseline_native_lbind)
./reproduce.sh train-capacity-ablation --backbone moment_detr --variant mlp_adapter --device cuda:0

# 5. Appendix Table 13 (tab_r2: -SA+QD multi-moment baseline)
./reproduce.sh train-sa-qd --backbone moment_detr --device cuda:0

# 6. Open-Domain QV-M^2-GMR Stage 1 & Stage 2 (Table 6; requires Section 2.3 full feature bank)
./reproduce.sh qvm2 stage1 --exp-root runs/qvm2_gmr --backbone moment_detr --method dmma --device cuda:0
./reproduce.sh qvm2 stage2 --exp-root runs/qvm2_gmr --backbone moment_detr --method dmma --device cuda:0

# 7. Non-DETR FlashVTG-GMR Frozen Stage-2 GEQ (Table 2 & Appendix Table 22)
./reproduce.sh flashvtg all --device cuda:0 --output runs/retrain_flashvtg
```

---

## 6. Asset Directory Layout

```text
UNIGMR_ASSETS/                                      # Defaults to repository root
├── checkpoints/                                    # 131 verified checkpoints
│   ├── baseline_original/<bb>/                     # Matched Baseline checkpoints (8)
│   ├── baseline_geq_auroc/<bb>/best_head.pt        # Frozen Baseline+GEQ heads (8)
│   ├── dmma_main/<bb>/best.pt                      # Main Stage-1 +DMMA checkpoints (8)
│   ├── dmma_geq_auroc/<bb>/best_head.pt            # Frozen DMMA+GEQ heads (8)
│   ├── dmma_joint_ft/<bb>/best.pt                  # End-to-End Joint FT checkpoints (8)
│   ├── dmma_abc/{none,A,B,C,AB,AC,BC,ABC}/         # DMMA 2^3 ablation checkpoints (57)
│   ├── ablation_capacity_lbind/<variant>/<bb>/     # Appendix Table 12 decoupling ablations (12)
│   ├── ablation_sa_qd/<bb>/best.pt                 # Appendix Table 13 8-backbone -SA+QD checkpoints (8)
│   ├── qvm2/{stage1,stage2}/<bb>/<m>/best.pt       # Table 6 QV-M^2-GMR checkpoints (12)
│   └── flashvtg/{baseline.ckpt,best_auroc.pt}      # Table 2/22 FlashVTG-GMR checkpoints (2)
├── fusion/<bb>.json                                # Validation-fitted local-global fusion weights (8, in Git)
├── configs/                                        # Stage-1, Stage-2, ABC, Joint FT, official & FlashVTG configs (in Git)
├── data/
│   ├── labels/                                     # Soccer-GMR train/val/test/query-style labels (GitHub Release)
│   ├── SoccerGMR_release_data_20261113/            # Pre-extracted CLIP, SlowFast & text features (GitHub Release)
│   └── qvm2_gmr/                                   # Table 6 17-split annotations & eval features (Google Drive)
├── recorded/video_mllm/                            # Archived 4B Video MLLM prediction shards (Google Drive)
├── evidence/external_mllm/                         # Reference MLLM evaluation summaries (Google Drive)
├── repro/                                          # Unified reproduction, training & verification scripts (in Git)
├── docs/CHECKPOINT_PATH_INDEX.md                   # Full checkpoint-to-table index (in Git)
└── results/
    ├── main_tables/                                # Machine-verified Tables 1–6 (MD, CSV, JSON, in Git)
    ├── appendix_tables/                            # Machine-verified Appendix Tables 8, 9, 12–18 (CSV, JSON, in Git)
    ├── tables/                                     # Synced LaTeX tables matching the paper (in Git)
    ├── checkpoints.csv                             # SHA-256 & byte manifest for all 131 active checkpoints (in Git)
    ├── table_methods.csv                           # Main & 2^3 ablation checkpoint routing (in Git)
    └── table_ablation_extra.csv                    # Appendix Table 12 & 13 checkpoint routing (in Git)
```

---

## 7. Script Index

| Script | Example Command | Purpose |
| :--- | :--- | :--- |
| [setup_environment.sh](setup_environment.sh) | `./setup_environment.sh --online` | Install the pinned Python/PyTorch environment in `.venv` |
| [verify.py](repro/verify.py) | `./reproduce.sh verify --sha256` | Verify SHA-256 hashes of all 131 active checkpoints and 8 data splits |
| [main_tables.py](repro/main_tables.py) | `./reproduce.sh main-tables --tables 1 2 3 4 5 6 --verify` | Live GPU reproduction & verification for Tables 1–6 (`--skip-latency` supported) |
| [appendix_tables.py](repro/appendix_tables.py) | `./reproduce.sh appendix-tables --main-preds runs/verify_paper --verify` | Live GPU reproduction & verification for Appendix Tables 8, 9, 12–18 |
| [eval_table4.py](repro/qvm2/eval_table4.py) | `./reproduce.sh qvm2 table4 --verify` | Live checkpoint evaluation for Table 6 (QV-M²-GMR 17 disjoint splits) |
| [training.py](repro/training.py) | `./reproduce.sh train --backbone moment_detr --method dmma` | Train Soccer-GMR Stage 1 (`baseline`, `dmma`, `abc-*`), Stage 2 (`baseline-geq`, `dmma-geq`), or `joint-ft` |
| [train_official_recipe.py](repro/train_official_recipe.py) | `./reproduce.sh train-official-recipe --help` | Train Stage-1 DMMA under per-backbone official training schedules |
| [train_capacity_lbind_ablation.py](repro/train_capacity_lbind_ablation.py) | `./reproduce.sh train-capacity-ablation --backbone moment_detr --variant mlp_adapter` | Train Appendix Table 12 (`tab_r1`) capacity vs. $\mathcal{L}_{\text{bind}}$ ablations |
| [train_sa_qd_ablation.py](repro/train_sa_qd_ablation.py) | `./reproduce.sh train-sa-qd --backbone moment_detr` | Train Appendix Table 13 (`tab_r2`) `-SA+QD` multi-moment ablation |
| [inference.py](repro/inference.py) | `./reproduce.sh infer --backbone moment_detr --method unigmr` | Single-backbone checkpoint inference and metric scoring on Soccer-GMR |
| [flashvtg.py](repro/flashvtg.py) | `./reproduce.sh flashvtg test --published-head --device cuda:0` | Evaluate or retrain FlashVTG-GMR + Stage-2 (Table 2 & Appendix Table 22) |
| [mllm.py](repro/mllm.py) | `./reproduce.sh mllm --model all --split standard` | Score archived 4B Video MLLM prediction shards (Table 2) |
| [latency.py](repro/latency.py) | `./reproduce.sh latency --backbone moment_detr --device cuda:0` | Optional single-GPU latency benchmark (Table 10) |
| [features.py](repro/features.py) | `./reproduce.sh features --help` | Optional raw-video CLIP/SlowFast feature extraction |

---

## Citation

If you find UniGMR useful in your research, please cite:

```bibtex
@article{unigmr,
  title     = {UniGMR: Unified Existence Decoupling and Query Decollapsing for Generalized Moment Retrieval},
  year      = {2026}
}
```

## License

UniGMR code is released under the [MIT License](LICENSE). Vendored backbones, FlashVTG-GMR, and feature extraction utilities retain their respective upstream licenses ([FlashVTG notices](code/flashvtg_gmr_upstream/UPSTREAM.md), [Lighthouse/CLIP notices](code/feature_extraction/UPSTREAM.md)).
