<div align="center">

# UniGMR

**UniGMR: Unified Multi-Moment Modeling and Existence Decoupling for Generalized Moment Retrieval**

[Overview](#overview) · [Highlights & Main Results](#highlights--main-results) · [Repository Structure](#repository-structure) · [Environment & Asset Setup](#environment--asset-setup) · [Pretrained Checkpoints](#pretrained-checkpoints) · [Reproduction Guide](#reproduction-guide) · [Training from Scratch](#training-from-scratch) · [Validation-Only Protocol](#validation-only-selection-guarantee) · [License](#license)

<img src="assets/fig2_unigmr_framework.png" width="900" alt="UniGMR framework: Stage-1 DMMA (Shared F, DQR, RTR with L_bind, GSD), frozen Stage-2 GEQ, and local-global non-negative existence fusion">

</div>

## Overview

**UniGMR** is a lightweight, architecture-agnostic two-stage plug-in framework for **Generalized Moment Retrieval (GMR)** across null-set ($n^*{=}0$), single-moment ($n^*{=}1$), and multi-moment ($n^*{>}1$) video queries:

1. **Stage 1 — Diversified Multi-Moment Adapter (DMMA)** ([dmma.py](src/unigmr/modules/dmma.py), [binding_loss.py](src/unigmr/modules/binding_loss.py)): inserted between DETR Decoder Layer 1 and Layers $2 \dots L_{\text{dec}}$ ($H^{(1)} \mapsto \widetilde{H}^{(1)}$, **+0.99M** parameters) following an *anchor-then-differentiate* strategy built on a shared text-conditioned probing kernel (**Shared $F$**):
   - **DQR** (*Dominant-Query Regularization*, train-only after $E_{\text{warmup}}{=}5$): softly pulls over-dominant slots back toward anchored context during training (identity at inference, zero runtime cost).
   - **RTR + $\mathcal{L}_{\text{bind}}$** (*Query-Aware Temporal Re-Binding*): anchors Hungarian-matched slot attention directly onto ground-truth foreground intervals to suppress background false positives ($\lambda_{\text{bind}}{=}0.20$).
   - **GSD** (*Gradient-Isolated Slot Differentiation*): subtracts the stop-gradient cross-slot mean context ($\lambda_{\text{nov}}{=}0.20$) so active slots specialize onto distinct moments.
2. **Stage 2 — Decoupled Global Event Query (GEQ) & Local–Global Fusion** ([geq.py](src/unigmr/modules/geq.py), [fusion.py](src/unigmr/modules/fusion.py)): strictly **freezes Stage 1** so multi-moment localization is preserved untouched, trains a learnable Global Event Query ($q_{\text{geq}}$) over frozen text tokens $T$ and hierarchical encoder memories $\{M_1, \dots, M_{L_{\text{enc}}}\}$ (**+1.58M** for $L_{\text{enc}}{=}2$, **+2.11M** for $L_{\text{enc}}{=}3$), and combines local **GMR Baseline Head** presence ($p_{\text{dmma}}$) with global presence ($p_{\text{geq}}$) via validation-fitted non-negative $L_2$-regularized logistic regression ($C{=}0.01$, $w_{\text{dmma}}, w_{\text{geq}} \ge 0$).

### Supported Backbones & Benchmarks
- **9 DETR Backbones on Soccer-GMR**: `moment_detr` (M-DETR), `qd_detr` (QD), `eatr` (EaTR), `uvcom` (UVCOM), `bam_detr` (BAM), `bm_detr` (BM), `sim_detr` (Sim), `amr` (2-Stage AMR: `pretrain` $K{=}10 \to$ `distill` $K{=}20$), and `cg_detr` (CG).
- **Open-Domain Cross-Dataset Transfer**: **QV-M²-GMR** across 17 video-disjoint test splits spanning 5 ID/OOD negative-mix tiers (`moment_detr`, `cg_detr`, `sim_detr`).
- **Non-DETR Stage-2 Transfer**: **FlashVTG-GMR** with frozen native spans and frozen 3-layer encoder memories (+2.11M GEQ).

### Evaluation Metrics
- **Localization ($n^* \ge 1$)**: overall **mAP**, multi-moment **M.AP** ($n^* \ge 2$), and 1-to-1 matched **SlotPrec** (diagnostic on $n^* \ge 2$).
- **Verification & End-to-End GMR**: high-recall null-set rejection accuracy (**N-Acc**, true negative rate on $n^*{=}0$ at validation-calibrated $\text{TPR}\ge 85\%$ on Soccer-GMR and $\text{TPR}\ge 90\%$ on QV-M²-GMR), Generalized mean IoU@1 (**G@1**), and threshold-integrated **G-AUC** ($\tau \in [0, 1]$).

---

## Highlights & Main Results

All authoritative paper numbers are stored in clean CSVs under [`results/`](results/) and verified directly against the archived checkpoints.

### Main Table 1 — Soccer-GMR 9-Backbone Comparison ([`table1_soccer_gmr_9bb.csv`](results/table1_soccer_gmr_9bb.csv))

| Backbone | Method | Std mAP ↑ | Std M.AP ↑ | Std N-Acc ↑ | Std G@1 ↑ | Std G-AUC ↑ | Full mAP ↑ | Full M.AP ↑ | Full N-Acc ↑ | Full G@1 ↑ | Full G-AUC ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M-DETR** | Baseline → **UniGMR** | 5.92 → **13.35** | 5.17 → **13.81** | 17.89 → **38.62** | 14.08 → **28.42** | 30.77 → **35.40** | 5.04 → **12.99** | 4.17 → **11.69** | 14.81 → **40.91** | 11.97 → **28.37** | 28.65 → **34.30** |
| **QD** | Baseline → **UniGMR** | 15.47 → **16.77** | 17.20 → **18.38** | 33.33 → **41.87** | 26.52 → **31.39** | 36.28 → **37.09** | 13.36 → **14.96** | 11.80 → 10.99 | 36.28 → **44.20** | 26.89 → **31.42** | 34.75 → **35.78** |
| **EaTR** | Baseline → **UniGMR** | 16.22 → **17.17** | 18.71 → **19.92** | 40.85 → **42.89** | 30.17 → **31.28** | 36.59 → **36.72** | 15.28 → 15.25 | 15.47 → 14.84 | 42.41 → **46.30** | 30.11 → **31.40** | 35.47 → **35.70** |
| **UVCOM** | Baseline → **UniGMR** | 18.33 → **19.29** | 23.62 → 20.54 | 42.07 → **50.20** | 31.70 → **36.75** | 37.53 → **38.36** | 15.00 → **18.40** | 14.78 → **18.94** | 44.80 → **49.14** | 31.37 → **34.41** | 35.99 → **37.13** |
| **BAM** | Baseline → **UniGMR** | 21.98 → **23.76** | 22.33 → **24.94** | 43.70 → **46.34** | 33.50 → **34.58** | 37.91 → **38.34** | 19.31 → **22.00** | 16.75 → **20.00** | 45.10 → **48.92** | 32.58 → **34.75** | 36.63 → **37.44** |
| **BM** | Baseline → **UniGMR** | 4.00 → **10.72** | 3.59 → **12.70** | 19.92 → **37.60** | 15.64 → **25.98** | 31.60 → **34.13** | 3.65 → **9.54** | 3.12 → **9.00** | 15.48 → **38.07** | 13.37 → **25.53** | 29.58 → **32.88** |
| **Sim** | Baseline → **UniGMR** | 20.30 → **22.39** | 20.49 → **23.50** | 32.52 → **42.68** | 26.99 → **32.00** | 35.68 → **37.63** | 19.47 → **20.51** | 19.17 → **21.10** | 32.46 → **50.56** | 26.54 → **34.15** | 34.28 → **36.24** |
| **AMR (2-Stage)** | Baseline → **UniGMR** | 18.38 → **21.43** | 21.27 → **23.44** | 37.60 → **43.09** | 28.85 → **32.27** | 36.48 → **37.64** | 17.23 → **19.77** | 16.03 → **18.89** | 52.58 → **53.48** | 34.46 → **35.25** | 36.35 → **37.00** |
| **CG** | Baseline → **UniGMR** | 16.51 → **18.76** | 18.38 → **21.10** | 35.98 → **42.07** | 28.49 → **32.63** | 36.79 → **38.26** | 14.22 → **17.41** | 11.28 → **15.26** | 40.01 → **44.05** | 29.25 → **32.26** | 35.46 → **37.17** |
| **9-BB Macro** | Baseline | 15.23 | 16.75 | 33.76 | 26.22 | 35.51 | 13.62 | 12.51 | 35.99 | 26.28 | 34.13 |
| **9-BB Macro** | + DMMA | **18.18** | **19.81** | 38.01 | 29.51 | 37.02 | **16.76** | **15.63** | 41.79 | 29.98 | 35.76 |
| **9-BB Macro** | **UniGMR** | **18.18** (+2.95) | **19.81** (+3.06) | **42.82** (+9.06) | **31.70** (+5.48) | **37.06** (+1.55) | **16.76** (+3.14) | **15.63** (+3.12) | **46.18** (+10.19) | **31.95** (+5.67) | **35.96** (+1.83) |

### Key Ablation & Transfer Highlights
- **DMMA $2^3$ Ablation ([`table2a_dmma_ablation_9bb.csv`](results/table2a_dmma_ablation_9bb.csv))**: Under unified 200-epoch training across all 9 backbones, Full DMMA (`RTR+DQR+GSD`) raises Standard/Full mAP from `15.23/13.62` to **`18.07/16.75`** (`17/18` wins over Baseline), whereas removing anchoring (`DQR+GSD`) stalls at `15.48/13.79` (`9/18`).
- **Capacity vs. $\mathcal{L}_{\text{bind}}$ ([`table2b_s2_capacity_lbind_3bb.csv`](results/table2b_s2_capacity_lbind_3bb.csv))**: Parameter-matched `MLP Adapter` (+0.99M) and unguided `RTR`/`DMMA w/o L_bind` fail to match foreground anchoring; `Full DMMA` outperforms `Baseline + Native L_bind` across both splits (`17.96/19.04` Std, `16.65/14.23` Full).
- **Open-Domain QV-M²-GMR ([`table3a_s8_qvm2_gmr.csv`](results/table3a_s8_qvm2_gmr.csv))**: Across 17 video-disjoint splits (5 ID/OOD tiers), 3-BB macro UniGMR achieves **`26.30` (+0.94) mAP**, **`88.43` (+2.64) N-Acc**, **`54.74` (+1.29) G@1**, and **`51.52` (+1.10) G-AUC**, with gains peaking at **`+3.38` N-Acc** under 100% OOD negatives.
- **Non-DETR FlashVTG-GMR ([`table3b_flashvtg_gmr.csv`](results/table3b_flashvtg_gmr.csv))**: Freezing native spans and attaching Stage-2 GEQ + Fusion raises Full-Decodable N-Acc from `43.16` to **`44.43` (+1.27)**, G@1 `31.97 → 32.29`, and G-AUC `36.31 → 36.64`.
- **Supplementary Verification**: Full 9-BB diagnostics (`-SA+QD`, 3-way slot decomposition, Oracle audit, 3-BB probing `FG-Top1%/FG-Act%` in [`table_s3_diagnostics.csv`](results/table_s3_diagnostics.csv)), 9-BB Stage-2 GEQ/Fusion/Joint FT ([`table_s4_geq_fusion_9bb.csv`](results/table_s4_geq_fusion_9bb.csv)), Video MLLMs ([`table_s5_video_mllm.csv`](results/table_s5_video_mllm.csv)), RTX 3090 latency ([`table_s6_latency.csv`](results/table_s6_latency.csv)), and 9-BB zero-shot query styles ([`table_s7_query_style_9bb.csv`](results/table_s7_query_style_9bb.csv)).

---

## Repository Structure

```text
UniGMR/
├── assets/
│   └── fig2_unigmr_framework.png          # UniGMR framework overview figure
├── configs/
│   ├── backbones/<bb>.json                # 9 DETR backbone configs (Table S1 schedules)
│   ├── experiments/                       # Hierarchical overrides (baseline, dmma, geq, joint_ft,
│   │   ├── abc/{none,A,B,C,AB,AC,BC,ABC}.json   # amr_distill, capacity_lbind, sa_qd, qvm2, flashvtg)
│   │   └── *.json
│   └── fusion/<bb>.json                   # Val-fitted non-negative fusion weights (all 9 DETR BBs)
├── results/
│   ├── checkpoints_manifest.csv           # Unified SHA-256 manifest for all 148 checkpoints
│   ├── table1_soccer_gmr_9bb.csv          # Main Table 1 (9-BB Soccer-GMR Standard & Full-Dec)
│   ├── table2a_dmma_ablation_9bb.csv      # Main Table 2(a) (9-BB unified 200-ep 2^3 ablation)
│   ├── table2b_s2_capacity_lbind_3bb.csv  # Main Table 2(b) & Supp. Table S2 (3-BB capacity/L_bind)
│   ├── table3a_s8_qvm2_gmr.csv            # Main Table 3(a) & Supp. Table S8 (QV-M²-GMR 17-split/5-tier)
│   ├── table3b_flashvtg_gmr.csv           # Main Table 3(b) (FlashVTG-GMR frozen Stage-2 transfer)
│   ├── table_s3_diagnostics.csv           # Supp. Table S3(a)/(b) & Fig. 3(a) diagnostics
│   ├── table_s4_geq_fusion_9bb.csv        # Supp. Table S4 & Fig. 3(b) (9-BB Stage-2 GEQ/Fusion/Joint FT)
│   ├── table_s5_video_mllm.csv            # Supp. Table S5 (Video MLLMs vs. UniGMR)
│   ├── table_s6_latency.csv               # Supp. Table S6 (RTX 3090 latency & parameter breakdown)
│   └── table_s7_query_style_9bb.csv       # Supp. Table S7 (9-BB zero-shot query-style robustness)
├── scripts/
│   ├── setup_symlinks.sh                  # Symlink external data/, checkpoints/, recorded/ via UNIGMR_ASSETS
│   ├── verify_checkpoints.py              # Verify 148 checkpoints (sizes/SHA-256), splits & quick parity
│   ├── run_table1_main.py                 # Reproduce & verify Main Table 1
│   ├── run_table2_ablations.py            # Reproduce & verify Main Table 2(a)/(b) & Table S2
│   ├── run_table3_transfer.py             # Reproduce & verify Main Table 3(a)/(b) & Table S8
│   ├── run_supp_diagnostics.py            # Reproduce & verify Supp. Tables S3(a)/(b), S4 & Fig. 3 data
│   ├── run_supp_benchmarks.py             # Reproduce & verify Supp. Tables S5, S6, S7
│   └── generate_figures.py                # Generate Fig. 1, Fig. 3 & live BAM-DETR 10-slot Fig. S1
├── src/unigmr/
│   ├── modules/{dmma,binding_loss,geq,fusion}.py   # Unified DMMA (RTR/DQR/GSD), L_bind, GEQ & Fusion
│   ├── backbones/{registry,loss,*_adapter,vendor/} # 9 process-isolated DETR backbones (incl. AMR)
│   ├── training/{stage1,stage2_geq,ablations,amr_stage2}.py
│   ├── evaluation/{official/,operating_points,inference,diagnostics,latency,visualization}.py
│   ├── qvm2/                              # Open-domain QV-M²-GMR prep, training & 17-split eval
│   ├── flashvtg/                          # Non-DETR FlashVTG-GMR Stage-2 GEQ transfer & upstream
│   ├── mllm/                              # Archived Video MLLM shard evaluator
│   ├── features/                          # Optional CLIP (ViT-B/32) + SlowFast feature extraction
│   └── cli.py                             # Unified `unigmr` CLI entrypoint
├── tests/                                 # Unit, config, hygiene, checkpoint & parity test suite
├── reproduce.sh                           # Top-level reproduction shell wrapper
├── pyproject.toml                         # Package metadata (`unigmr`) & CLI entrypoint
├── requirements.txt                       # Core Python dependencies
└── LICENSE                                # MIT License
```

*(Gitignored local asset paths created via `scripts/setup_symlinks.sh` or extraction: `data/`, `checkpoints/`, `recorded/`, `runs/`.)*

---

## Environment & Asset Setup

### 1. Python Environment
Reference environment: Linux `x86_64`, **Python 3.10**, **PyTorch 2.6.0**, **torchvision 0.21.0**, **CUDA 12.4**.

```bash
git clone https://github.com/chinagalaxy2002/UniGMR.git
cd UniGMR

# Option A: Install editable package (exposes the `unigmr` CLI)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[viz,test]"

# Option B: Use an existing conda/venv environment with PyTorch 2.6+cu124
pip install -r requirements.txt
export UNIGMR_PYTHON="$(which python)"     # honored automatically by ./reproduce.sh
```

*(Install `gdown` and `zstd` if downloading and unpacking `.tar.zst` bundles from the CLI.)*

### 2. Symlink-Based Asset Setup (`UNIGMR_ASSETS`)
UniGMR keeps the Git checkout lightweight and resolves `data/`, `checkpoints/`, and `recorded/` from `UNIGMR_ASSETS` (or local symlinks in the repository root):

```bash
# If you store datasets and checkpoints in an external directory (e.g., shared storage):
export UNIGMR_ASSETS="/path/to/unigmr_assets"
./reproduce.sh setup "$UNIGMR_ASSETS"
# Equivalent direct invocation:
bash scripts/setup_symlinks.sh "$UNIGMR_ASSETS"
```

`scripts/setup_symlinks.sh` links `data/`, `recorded/`, and all 12 checkpoint groups (`baseline_original`, `dmma_main`, `dmma_geq_auroc`, `baseline_geq_auroc`, `dmma_joint_ft`, `dmma_abc`, `ablation_capacity_lbind`, `ablation_sa_qd`, `qvm2`, `flashvtg`, `amr`, `amr_stage2`) into the workspace without duplicating binary files.

### 3. Downloading Datasets & Pre-Extracted Features
No raw `.mp4` videos or external Video MLLM weights are needed to reproduce any table or figure.

```bash
export UNIGMR_ASSETS="${UNIGMR_ASSETS:-$PWD}"
DOWNLOAD_DIR="$PWD/../unigmr_downloads"
mkdir -p "$UNIGMR_ASSETS" "$DOWNLOAD_DIR/soccer_gmr_data"

# Download Soccer-GMR labels & pre-extracted CLIP + SlowFast features (~2.05 GiB)
# from the repository's latest GitHub Release:
gh release download --repo chinagalaxy2002/UniGMR \
  --pattern 'unigmr-data-*.tar.zst' --pattern 'unigmr-data-SHA256SUMS' \
  --dir "$DOWNLOAD_DIR/soccer_gmr_data"

(
  set -e
  cd "$DOWNLOAD_DIR/soccer_gmr_data"
  sha256sum --check unigmr-data-SHA256SUMS
  for archive in unigmr-data-*.tar.zst; do
    tar --zstd -xf "$archive" -C "$UNIGMR_ASSETS"
  done
)
```

*(Without `gh`, download the five `unigmr-data-*` files directly from the [latest GitHub Release](https://github.com/chinagalaxy2002/UniGMR/releases/latest). For optional raw-video CLIP/SlowFast extraction, see `python -m unigmr.features.extract --help`.)*

---

## Pretrained Checkpoints

All **148 validation-selected checkpoints** are indexed with exact byte sizes and SHA-256 digests in [`results/checkpoints_manifest.csv`](results/checkpoints_manifest.csv):

- **131 checkpoints** (8 Soccer-GMR DETR backbones across Main / $2^3$ ABC / Capacity & $\mathcal{L}_{\text{bind}}$ / `-SA+QD` / GEQ / Joint FT + 12 QV-M²-GMR + 2 FlashVTG-GMR) plus QV-M²-GMR 17-split eval data and archived 4B Video MLLM shards are hosted on Google Drive in [**`UniGMR_Reproduction_20261204`**](https://drive.google.com/drive/folders/1sIk8akwI35MIrdamGIOT8HmCSF_se4PT) and [**`UniGMR_Reproduction_Addendum_20261209`**](https://drive.google.com/drive/folders/16l8MLx1Qo_RjLy4kweBSwAEuuHoZ1Qob).
- **17 AMR 2-Stage checkpoints** (`checkpoints/amr/` Stage-1 pretrain teachers and `checkpoints/amr_stage2/` Stage-2 distill, GEQ, Joint FT, ABC, and `-SA+QD` weights; 1.59 GiB total) are SHA-256 indexed in [`results/checkpoints_manifest.csv`](results/checkpoints_manifest.csv) and currently marked **`pending-upload`** for Google Drive archival; they can also be reproduced directly from pre-extracted features via the AMR 2-Stage commands in [Training from Scratch](#training-from-scratch).

| Archive / Bundle | Size | SHA-256 (prefix) | Contents | Status / Link |
| :--- | ---: | :--- | :--- | :--- |
| `unigmr-checkpoints-main-baseline-20261204.tar.zst` | 944 MiB | `ede784cd69a2` | 16 Baseline & Baseline+GEQ checkpoints (8 DETR BBs) | [Google Drive](https://drive.google.com/file/d/1BNzefaB01dP4qvoYRP_1xk5frzyXHx5i/view?usp=sharing) |
| `unigmr-checkpoints-main-dmma-20261204.tar.zst` | 1.14 GiB | `babc73092ca3` | 18 +DMMA, DMMA+GEQ & FlashVTG checkpoints | [Google Drive](https://drive.google.com/file/d/1spDknf_uld1lflq4qDow3bU2omQFLL6m/view?usp=sharing) |
| `unigmr-checkpoints-main-jointft-20261204.tar.zst` | 1.12 GiB | `eb6dcf9d31b8` | 8 End-to-End Joint FT checkpoints (Table S4) | [Google Drive](https://drive.google.com/file/d/1DEVTVvpN87oyKRu2h45oEnA_sbsoBDvs/view?usp=sharing) |
| `unigmr-checkpoints-dmma-abc-part1-20261204.tar.zst` | 1.32 GiB | `a78881088252` | 32 DMMA $2^3$ checkpoints: `none, A, B, C` (Table 2(a)) | [Google Drive](https://drive.google.com/file/d/163gczB31ykdy3Zjym0-PqU9-kFhOy6bG/view?usp=sharing) |
| `unigmr-checkpoints-dmma-abc-part2-20261204.tar.zst` | 1.15 GiB | `d65dc48b31e6` | 25 DMMA $2^3$ checkpoints: `AB, AC, BC, ABC/sim` (Table 2(a)) | [Google Drive](https://drive.google.com/file/d/1Szu9T43q2leaEwSjb7d6qd3XLDbTk-yF/view?usp=sharing) |
| `unigmr-checkpoints-appendix-ablations-20261204.tar.zst` | 1.53 GiB | `c1f12339428f` | 12 Capacity/$\mathcal{L}_{\text{bind}}$ + 4 `-SA+QD` checkpoints | [Google Drive](https://drive.google.com/file/d/1yVlgdbdJ_4SXy9IYHb445RDkzLCpAA3B/view?usp=sharing) |
| `unigmr-checkpoints-saqd-8bb-addendum-20261209.tar.zst` | 165 MiB | `3c4c28e53505` | 4 `-SA+QD` checkpoints (`bm, eatr, sim, uvcom`) | [Google Drive](https://drive.google.com/file/d/19Mpr3yUHWMpMD7XhmU6uHUGWNwN7yLwW/view?usp=sharing) |
| `unigmr-checkpoints-qvm2-20261127.tar.zst` | 492 MiB | `c4b66bb1515d` | 12 QV-M²-GMR Stage-1 & Stage-2 checkpoints (Table 3(a)) | [Google Drive](https://drive.google.com/file/d/1vhCrRGJl4S4A_VDSukcoCBUcx-8jBZmE/view?usp=sharing) |
| `unigmr-data-qvm2-table4-eval-20261127.tar.zst` | 1.14 GiB | `83072347339d` | QV-M²-GMR 17-split annotations & eval features (`data/qvm2_gmr/`) | [Google Drive](https://drive.google.com/file/d/1V7loZaaBt76sj3bH7RVvVAT_0OelVBE1/view?usp=sharing) |
| `unigmr-recorded-mllm-table5-20261127.tar.zst` | 14.3 MiB | `81717a2fbcdc` | Archived 4B Video MLLM shards (`recorded/video_mllm/`, Table S5) | [Google Drive](https://drive.google.com/file/d/1QRh7_3vSNb8-9TIt0_HDUfgMt2VB5hel/view?usp=sharing) |
| `SHA256SUMS` *(Base Bundle)* | 1.0 KB | — | Archive checksums for the 9 base `.tar.zst` bundles | [Google Drive](https://drive.google.com/file/d/1ELQvHREV6RTqVAWSG0_3kmajwD8L32CY/view?usp=sharing) |
| `SHA256SUMS` *(Addendum)* | 120 B | — | Archive checksum for the `-SA+QD` addendum | [Google Drive](https://drive.google.com/file/d/1PCMjHAvHRt4kt6qAORaSh3AMqgqS_fBs/view?usp=sharing) |
| **AMR 2-Stage Checkpoints** *(17 files)* | 1.59 GiB | *see manifest* | `checkpoints/amr/` (2) & `checkpoints/amr_stage2/` (15) | `pending-upload` *(retrainable via CLI)* |
| **QV-M²-GMR Full Training Feature Bank** *(optional)* | 5.7 GiB | — | 12,562-clip training bank for retraining Table 3(a) from scratch | [Google Drive Folder](https://drive.google.com/drive/folders/1hC7QfyjQDTy9A9ma_DtsCHSGL8738XzS) |

```bash
# Download & extract the 131 hosted checkpoints + QV-M^2 eval + MLLM shards:
mkdir -p "$DOWNLOAD_DIR/unigmr_bundle" "$DOWNLOAD_DIR/unigmr_addendum"
gdown --folder "https://drive.google.com/drive/folders/1sIk8akwI35MIrdamGIOT8HmCSF_se4PT" -O "$DOWNLOAD_DIR/unigmr_bundle"
gdown --folder "https://drive.google.com/drive/folders/16l8MLx1Qo_RjLy4kweBSwAEuuHoZ1Qob" -O "$DOWNLOAD_DIR/unigmr_addendum"

(
  set -e
  cd "$DOWNLOAD_DIR/unigmr_bundle" && sha256sum --check SHA256SUMS
  for archive in unigmr-*.tar.zst; do tar --zstd -xf "$archive" -C "$UNIGMR_ASSETS"; done
  cd "$DOWNLOAD_DIR/unigmr_addendum" && sha256sum --check SHA256SUMS
  tar --zstd -xf unigmr-checkpoints-saqd-8bb-addendum-20261209.tar.zst -C "$UNIGMR_ASSETS"
)
```

---

## Reproduction Guide

### 1. Integrity & Quick Parity Verification
```bash
# Verify all 148 checkpoints (exact byte sizes + full SHA-256) and 8 Soccer-GMR splits,
# plus strict=True loading across diverse checkpoint families:
./reproduce.sh verify --sha256 --quick-parity
# Equivalent script invocation:
python scripts/verify_checkpoints.py --sha256 --quick-parity
```

### 2. Paper-to-Command Reproduction Matrix
Every paper table and figure maps directly to a dedicated runner in `scripts/` and `./reproduce.sh` (pass `--devices cuda:0 --jobs-per-device 2` on a single GPU, or `--devices cuda:0 cuda:1 --jobs-per-device 4` on dual GPUs):

| Paper Item | Reference CSV | Exact Reproduction & Verification Command |
| :--- | :--- | :--- |
| **Main Table 1** (9-BB Soccer-GMR Standard & Full-Dec) | [`table1_soccer_gmr_9bb.csv`](results/table1_soccer_gmr_9bb.csv) | `./reproduce.sh table1 --devices cuda:0 cuda:1 --jobs-per-device 4 --output runs/table1 --verify` |
| **Main Table 2(a)** (9-BB 200-ep DMMA $2^3$ Ablation) | [`table2a_dmma_ablation_9bb.csv`](results/table2a_dmma_ablation_9bb.csv) | `./reproduce.sh table2 --part 2a --main-preds runs/table1 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify` |
| **Main Table 2(b) & Table S2** (3-BB Capacity & $\mathcal{L}_{\text{bind}}$) | [`table2b_s2_capacity_lbind_3bb.csv`](results/table2b_s2_capacity_lbind_3bb.csv) | `./reproduce.sh table2 --part 2b --main-preds runs/table1 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify` |
| **Main Table 3(a) & Table S8** (QV-M²-GMR 17-Split / 5-Tier) | [`table3a_s8_qvm2_gmr.csv`](results/table3a_s8_qvm2_gmr.csv) | `./reproduce.sh table3 --part qvm2 --devices cuda:0 cuda:1 --jobs-per-device 3 --verify` |
| **Main Table 3(b)** (FlashVTG-GMR Frozen Stage-2 Transfer) | [`table3b_flashvtg_gmr.csv`](results/table3b_flashvtg_gmr.csv) | `./reproduce.sh table3 --part flashvtg --devices cuda:0 --verify` *(CPU replay: add `--replay-flashvtg`)* |
| **Supp. Table S1** (Hyperparameters & Per-BB Schedules) | `configs/backbones/*.json` | Declarative hierarchical configs composed via `unigmr.config.compose_config` |
| **Supp. Table S3(a) & Fig. 3(a)** (9-BB `-SA+QD`, 3-Way Slot Decomp., Oracle) | [`table_s3_diagnostics.csv`](results/table_s3_diagnostics.csv) | `./reproduce.sh supp-diagnostics --part s3a --main-preds runs/table1 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify` |
| **Supp. Table S3(b)** (3-BB DMMA Probing `FG-Top1%`/`FG-Act%`) | [`table_s3_diagnostics.csv`](results/table_s3_diagnostics.csv) | `./reproduce.sh supp-diagnostics --part s3b --devices cuda:0 --verify` |
| **Supp. Table S4 & Fig. 3(b)** (9-BB Stage-2 GEQ, Fusion, Joint FT) | [`table_s4_geq_fusion_9bb.csv`](results/table_s4_geq_fusion_9bb.csv) | `./reproduce.sh supp-diagnostics --part s4 --main-preds runs/table1 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify` |
| **Supp. Table S5** (Video MLLMs vs. UniGMR on Standard) | [`table_s5_video_mllm.csv`](results/table_s5_video_mllm.csv) | `./reproduce.sh supp-benchmarks --part s5 --main-preds runs/table1 --verify` |
| **Supp. Table S6** (RTX 3090 3-Stage Latency & Params) | [`table_s6_latency.csv`](results/table_s6_latency.csv) | `./reproduce.sh supp-benchmarks --part s6 --devices cuda:0 --latency-queries 120 --latency-warmup 20 --verify` |
| **Supp. Table S7** (9-BB Zero-Shot Query-Style Robustness) | [`table_s7_query_style_9bb.csv`](results/table_s7_query_style_9bb.csv) | `./reproduce.sh supp-benchmarks --part s7 --main-preds runs/table1 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify` |
| **Fig. 1, Fig. 3 & Fig. S1** (Paper & Supp. Figures) | [`results/`](results/) + BAM ckpts | `./reproduce.sh figures --figures all --results-dir results --output runs/figures --device cuda:0` |

### 3. Unified CLI Examples (`unigmr` / `./reproduce.sh`)
```bash
# Run all paper tables end-to-end via the unified CLI:
./reproduce.sh cli table all --devices cuda:0 cuda:1 --jobs-per-device 4 --output runs/repro_all --verify

# Single-backbone evaluation across Soccer-GMR splits (e.g., BAM-DETR or 2-Stage AMR):
./reproduce.sh eval --backbone bam_detr --method unigmr --splits val test_standard test_full --device cuda:0
./reproduce.sh eval --backbone amr      --method unigmr --splits val test_standard test_full --device cuda:0

# Fit validation-only non-negative local-global fusion (C=0.01) + 5-fold video-grouped CV sweep:
./reproduce.sh fuse --local-val runs/val_dmma.jsonl --geq-val runs/val_geq.jsonl --c 0.01 --cv-sweep --output runs/fusion.json

# Run DMMA probing attention diagnostics (FG-Top1% / FG-Act%) or 3-way slot decomposition:
./reproduce.sh diagnose --mode probing --backbones moment_detr qd_detr bam_detr --device cuda:0
./reproduce.sh latency --backbones moment_detr cg_detr sim_detr bam_detr --device cuda:0 --queries 120 --warmup 20

# Generate Fig. S1 (BAM-DETR 10-slot Decoder Layer-1 cross-attention heatmap) directly from checkpoints:
./reproduce.sh figures --figures figs1 --device cuda:0 --output runs/figures
```

---

## Training from Scratch

All **148 checkpoints** are retrainable from pre-extracted CLIP + SlowFast `.npz` features using the exact Supplement Table S1 per-backbone schedules defined in `configs/backbones/*.json`:

```bash
# 1. Soccer-GMR Main Stage 1 (8 standard DETR backbones: Baseline & +DMMA)
#    (Schedules auto-loaded from configs/backbones/<bb>.json, incl. Sim-DETR 400-ep lr=5e-5,
#     EaTR Baseline bs=32 vs +DMMA bs=8 pat=20, UVCOM Baseline pat=50 vs +DMMA pat=20,
#     and pat=50 for M-DETR/QD/CG/BAM)
for bb in moment_detr qd_detr cg_detr sim_detr eatr bm_detr bam_detr uvcom; do
  ./reproduce.sh train --backbone "$bb" --method baseline --device cuda:0 --output "runs/retrain/stage1/$bb/baseline"
  ./reproduce.sh train --backbone "$bb" --method dmma     --device cuda:0 --output "runs/retrain/stage1/$bb/dmma"
done

# 2. Soccer-GMR Stage 2 Frozen GEQ & Joint FT Control (8 standard DETR backbones)
#    (Omit --stage1-checkpoint to train directly atop the archived checkpoints under checkpoints/)
for bb in moment_detr qd_detr cg_detr sim_detr eatr bm_detr bam_detr uvcom; do
  ./reproduce.sh train --backbone "$bb" --method baseline-geq --stage1-checkpoint "runs/retrain/stage1/$bb/baseline/best.pt" --device cuda:0 --output "runs/retrain/stage2_geq/$bb/baseline"
  ./reproduce.sh train --backbone "$bb" --method dmma-geq     --stage1-checkpoint "runs/retrain/stage1/$bb/dmma/best.pt"     --device cuda:0 --output "runs/retrain/stage2_geq/$bb/dmma"
  ./reproduce.sh train --backbone "$bb" --method joint-ft     --stage1-checkpoint "runs/retrain/stage1/$bb/dmma/best.pt"     --device cuda:0 --output "runs/retrain/joint_ft/$bb"
done

# 3. 9th Backbone: AMR Native 2-Stage (pretrain 200 ep pat=50 -> distill 100 ep pat=30) + Stage-2 GEQ / Ablations
./reproduce.sh train --backbone amr --method amr-pretrain --amr-regime baseline --device cuda:0 --output runs/retrain_amr/pretrain_baseline
./reproduce.sh train --backbone amr --method amr-distill  --amr-regime baseline --stage1-checkpoint runs/retrain_amr/pretrain_baseline/best.pt --device cuda:0 --output runs/retrain_amr/distill_baseline
./reproduce.sh train --backbone amr --method amr-pretrain --amr-regime dmma     --device cuda:0 --output runs/retrain_amr/pretrain_dmma
./reproduce.sh train --backbone amr --method amr-distill  --amr-regime dmma     --stage1-checkpoint runs/retrain_amr/pretrain_dmma/best.pt     --device cuda:0 --output runs/retrain_amr/distill_dmma
./reproduce.sh train --backbone amr --method amr-geq      --stage1-checkpoint runs/retrain_amr/distill_dmma/best.pt     --device cuda:0 --output runs/retrain_amr/geq
./reproduce.sh train --backbone amr --method amr-base-geq --stage1-checkpoint runs/retrain_amr/distill_baseline/best.pt --device cuda:0 --output runs/retrain_amr/base_geq
./reproduce.sh train --backbone amr --method amr-joint-ft --stage1-checkpoint runs/retrain_amr/distill_dmma/best.pt     --device cuda:0 --output runs/retrain_amr/joint_ft
for mask in A AB AC BC; do
  ./reproduce.sh train --backbone amr --method amr-abc --mask "$mask" --device cuda:0 --output runs/retrain_amr
done
./reproduce.sh train --backbone amr --method amr-sa-qd --device cuda:0 --output runs/retrain_amr

# 4. Stage-1 DMMA 2^3 Component Ablation (Table 2(a): unified 200-ep)
for bb in moment_detr qd_detr cg_detr sim_detr eatr bm_detr bam_detr uvcom; do
  for m in abc-none abc-A abc-B abc-C abc-AB abc-AC abc-BC; do
    ./reproduce.sh train --backbone "$bb" --method "$m" --device cuda:0 --output "runs/retrain_abc/$m/$bb"
  done
done
./reproduce.sh train --backbone sim_detr --method abc-ABC --device cuda:0 --output runs/retrain_abc/abc-ABC/sim_detr

# 5. Capacity & L_bind Decoupling Controls (Table 2(b) / Table S2: 3 backbones x 4 controls)
for bb in moment_detr qd_detr bam_detr; do
  for v in mlp_adapter rtr_noloss dmma_noloss baseline_native_lbind; do
    ./reproduce.sh train --backbone "$bb" --method "$v" --device cuda:0 --output "runs/retrain_cap/$v/$bb"
  done
done

# 6. -SA+QD Multi-Moment Diagnostics (Fig. 3(a) / Table S3(a))
for bb in moment_detr qd_detr cg_detr sim_detr eatr bm_detr bam_detr uvcom; do
  ./reproduce.sh train --backbone "$bb" --method sa_qd --device cuda:0 --output "runs/retrain_saqd/$bb"
done

# 7. Cross-Domain QV-M^2-GMR (Table 3(a) / Table S8; requires full QV-M^2 training feature bank)
for bb in moment_detr cg_detr sim_detr; do
  python -m unigmr.qvm2.train_stage1 --backbone "$bb" --method baseline --exp-root runs/qvm2_gmr --device cuda:0
  python -m unigmr.qvm2.train_stage1 --backbone "$bb" --method dmma     --exp-root runs/qvm2_gmr --device cuda:0
  python -m unigmr.qvm2.train_stage2 --backbone "$bb" --method baseline --exp-root runs/qvm2_gmr --device cuda:0
  python -m unigmr.qvm2.train_stage2 --backbone "$bb" --method dmma     --exp-root runs/qvm2_gmr --device cuda:0
done

# 8. Non-DETR FlashVTG-GMR Frozen Stage-2 GEQ (Table 3(b))
python -m unigmr.flashvtg.runner all --device cuda:0 --output runs/retrain_flashvtg
```

---

## Validation-Only Selection Guarantee

Every training, calibration, and fusion procedure enforces strict zero-leakage validation-only selection (`test_used = False`):
- **Stage 1 (`stage1.py`, `amr_stage2.py`, `ablations.py`)**: checkpoints are selected exclusively by validation `mAP`; test splits are never loaded during training.
- **Stage 2 (`stage2_geq.py`, `flashvtg/runner.py`)**: all Stage-1 weights are frozen (`eval()`, `requires_grad=False`) with per-epoch SHA-256 weight-digest assertions guaranteeing zero backbone drift; GEQ heads are selected by validation AUROC.
- **Fusion & Threshold Calibration (`fusion.py`, `operating_points.py`)**: non-negative fusion weights $(w_{\text{dmma}}, w_{\text{geq}}, b)$ ($C{=}0.01$), Platt calibration, and high-recall decision thresholds $\tau$ ($\text{TPR}\ge 85\%$ on Soccer-GMR, $\text{TPR}\ge 90\%$ on QV-M²-GMR) are fitted strictly on the validation split and frozen before test evaluation.

---

## Citation

If you find **UniGMR** useful in your research, please cite:

```bibtex
@article{unigmr2026,
  title   = {UniGMR: Unified Multi-Moment Modeling and Existence Decoupling for Generalized Moment Retrieval},
  year    = {2026}
}
```

## License

UniGMR code is released under the [MIT License](LICENSE). Vendored DETR backbones, FlashVTG-GMR, and optional feature-extraction utilities retain their respective upstream licenses ([Backbone Provenance](src/unigmr/backbones/SOURCE_MANIFEST.json), [FlashVTG License](src/unigmr/flashvtg/LICENSE), [Feature Extraction Notices](src/unigmr/features/UPSTREAM.md)).
