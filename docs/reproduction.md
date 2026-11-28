# Reproduction Guide

Run `./setup_environment.sh --online` from a fresh GitHub clone (or `./setup_environment.sh --offline` from an offline delivery bundle). The installer targets Linux `x86_64`, Python `3.10`, PyTorch `2.6.0+cu124`, torchvision `0.21.0+cu124`, NumPy `2.2.5`, scikit-learn `1.7.2`, and `nncore==0.4.7`. Set `SOCCERGMR_PYTHON` to use an existing Python interpreter instead of `.venv/bin/python`.

## Main-Paper Results and Entry Points (Tables 1–5)

| Paper Result | Command |
| --- | --- |
| **All Main-Paper Tables (Tables 1–5)** | `./reproduce.sh main-tables --tables 1 2 3 4 5 --devices cuda:0 --jobs-per-device 2 --verify --save-results` |
| **Table 1** (`tab:main_8backbones`, 8 DETR backbones) | `./reproduce.sh main-tables --tables 1 --verify` (summary: `./reproduce.sh report`) |
| **Table 2** (`tab:dmma_abc_ablation`, $2^3$ DMMA ablation) | `./reproduce.sh main-tables --tables 2 --verify` |
| **Table 3** (`tab:geq_operating_points`, Stage-2 GEQ & Joint FT) | `./reproduce.sh main-tables --tables 3 --verify` |
| **Table 4** (`tab:qvm2_main`, QV-M²-GMR 17 disjoint splits) | `./reproduce.sh qvm2 table4 --devices cuda:0 --jobs-per-device 2 --verify` |
| **Table 5** (`tab:mllm_comparison`, MLLMs, FlashVTG, DETR+UniGMR) | `./reproduce.sh main-tables --tables 5 --devices cuda:0 --verify` |
| **Single-backbone Soccer-GMR inference** | `./reproduce.sh infer --backbone moment_detr --method unigmr --split test_standard test_full --device cuda:0` |
| **FlashVTG-GMR Stage-2 standalone eval/timing** | `./reproduce.sh flashvtg prepare --published-head && ./reproduce.sh flashvtg test --published-head --device cuda:0 && ./reproduce.sh flashvtg benchmark --published-head --device cuda:0` |
| **4B Video MLLM shard replay** | `./reproduce.sh mllm --model all --split standard` |
| **DETR+UniGMR RTX 3090 latency** | `./reproduce.sh latency --backbone moment_detr --device cuda:0 --output runs/latency` |

[Verified main-paper outputs](../results/main_tables/README.md) · [Paper LaTeX tables](../results/tables/) · [Checkpoint manifest](../results/checkpoints.csv) · [Checkpoint-to-table map](../results/table_methods.csv)

## Paper Inputs & Directory Layout

Set `UNIGMR_ASSETS` to the root of the extracted reproduction assets (defaults to the repository root if unset).

```text
UNIGMR_ASSETS/
├── checkpoints/                  # 110 verified checkpoints listed in results/checkpoints.csv
│   ├── baseline_original/<bb>/
│   ├── baseline_geq_auroc/<bb>/
│   ├── dmma_main/<bb>/best.pt
│   ├── dmma_geq_auroc/<bb>/best_head.pt
│   ├── dmma_abc/{none,A,B,C,AB,AC,BC}/<bb>/best.pt
│   ├── dmma_joint_ft/<bb>/best.pt
│   ├── qvm2/{stage1,stage2}/{moment_detr,cg_detr,sim_detr}/{baseline,dmma}/best.pt
│   └── flashvtg/{baseline.ckpt,best_auroc.pt}
├── data/
│   ├── labels/<split>.jsonl
│   ├── SoccerGMR_release_data_20261113/
│   │   ├── MANIFEST.json
│   │   └── features/{Standard,Full}/{clip,slowfast,clip_text}/
│   ├── query_style_text_features/
│   │   ├── manifest.csv
│   │   └── <style>/{clip,slowfast,clip_text}/
│   └── qvm2_gmr/                 # Table 4 annotations, 17 disjoint splits & eval features
├── recorded/video_mllm/          # Table 5 archived 4B Video MLLM shards
└── evidence/external_mllm/       # Table 5 reference MLLM summaries
```

## Download Paper Assets

### 1. Soccer-GMR Labels & Features (GitHub Release)

Download the four `.tar.zst` archives and `unigmr-data-SHA256SUMS` from [GitHub Release `icme-reproduction-20261121.2`](https://github.com/chinagalaxy2002/UniGMR/releases/tag/icme-reproduction-20261121.2):

```bash
export UNIGMR_ASSETS="$PWD"
DOWNLOAD_DIR="$PWD/../unigmr_downloads"
mkdir -p "$UNIGMR_ASSETS" "$DOWNLOAD_DIR/soccergmr_data"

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

### 2. Main-Paper Checkpoints, QV-M²-GMR Table 4 Eval & Table 5 MLLM Shards (Google Drive)

Download the folder [**`UniGMR_MainPaper_Reproduction_20261127`**](https://drive.google.com/drive/folders/1_vwUpJVhe_f5A3EokSboMO8ZDDa9Na3A) (contains all 4 `.tar.zst` archives, `SHA256SUMS`, `checkpoints.csv`, and `README.md`):

```bash
mkdir -p "$DOWNLOAD_DIR/main_bundle"
gdown --folder "https://drive.google.com/drive/folders/1_vwUpJVhe_f5A3EokSboMO8ZDDa9Na3A" \
  -O "$DOWNLOAD_DIR/main_bundle"

(
  set -e
  cd "$DOWNLOAD_DIR/main_bundle"
  sha256sum --check SHA256SUMS
  for archive in unigmr-*.tar.zst; do
    tar --zstd -xf "$archive" -C "$UNIGMR_ASSETS"
  done
)
```

Verify all 110 checkpoints and 8 Soccer-GMR splits, then run live reproduction:

```bash
./reproduce.sh verify --sha256
./reproduce.sh main-tables --tables 1 2 3 4 5 --devices cuda:0 --jobs-per-device 2 --verify
```

For full QV-M²-GMR retraining from scratch (optional for Table 4), download [**`UniGMR_QVM2_GMR_Dataset_20261124`**](https://drive.google.com/drive/folders/1hC7QfyjQDTy9A9ma_DtsCHSGL8738XzS) and see [docs/qvm2.md](qvm2.md) and [docs/qvm2_data.md](qvm2_data.md).

## Eight DETR Backbones — Training & Inference Notes

```bash
./reproduce.sh infer --backbone moment_detr --method unigmr \
  --split test_standard test_full --device cuda:0

./reproduce.sh infer --backbone cg_detr --method abc-AC \
  --split test_standard test_full --device cuda:0

./reproduce.sh train --backbone moment_detr --method dmma --device cuda:0
./reproduce.sh train --backbone moment_detr --method dmma-geq --device cuda:0
./reproduce.sh train --backbone moment_detr --method joint-ft --device cuda:0
```

- All 8 `Baseline` checkpoints use the official GMR reference configurations (`checkpoints/baseline_original/<bb>/`), and all 8 `+ DMMA` checkpoints (`checkpoints/dmma_main/<bb>/best.pt`) are pure Val-mAP selected (`test_used = False`).
- `baseline-geq` and `dmma-geq` strictly freeze Stage 1 and select by `Val AUROC` (`patience=20`, up to `200` epochs).
- `joint-ft` (`checkpoints/dmma_joint_ft/<bb>/best.pt`) initializes from the frozen Stage-1 DMMA checkpoint and jointly fine-tunes (`lr_native=1e-5`, `lr_head=3e-5`, selected by `min Val Orc-gap`).
- `unigmr` applies validation-fitted non-negative $L_2$ logistic regression (`C=0.01`, `w_dmma, w_geq >= 0`; archived in `fusion/<bb>.json` and refitted live during `./reproduce.sh main-tables`).
- For Table 2, DMMA component letters in `checkpoints/dmma_abc/` map as `A = RTR (L_bind)`, `B = GSD`, `C = DQR`.
- Full per-checkpoint training budgets and validation-selection provenance are recorded in [results/paper_method_training_budgets.csv](../results/paper_method_training_budgets.csv).

## FlashVTG-GMR Stage 2

The checkout includes the pinned FlashVTG-GMR source (`code/flashvtg_gmr_upstream/`). The environment installer provides `nncore==0.4.7`. [Vendored source and license](../code/flashvtg_gmr_upstream/UPSTREAM.md)

```bash
./reproduce.sh flashvtg prepare --published-head
./reproduce.sh flashvtg smoke --published-head --device cuda:0
./reproduce.sh flashvtg test --published-head --device cuda:0
./reproduce.sh flashvtg benchmark --published-head --device cuda:0
```

Use `./reproduce.sh flashvtg all --device cuda:0 --output runs/flashvtg_retrain` to retrain the frozen Stage-2 GEQ head from scratch.

Outputs default to `runs/`. See the [script index](../README.md#script-index) for the complete command reference.
