<div align="center">

# UniGMR

**UniGMR: Unified Multi-Moment Modeling and Existence Decoupling for Generalized Moment Retrieval**

<img src="assets/fig2_unigmr_framework.png" width="860" alt="UniGMR Framework Overview">

</div>

## Overview

**UniGMR** is a lightweight two-stage plug-in framework for **Generalized Moment Retrieval (GMR)** across null-set ($n^*{=}0$), single-moment ($n^*{=}1$), and multi-moment ($n^*{>}1$) queries:

- **Stage 1 — DMMA (`+0.99M`)**: Inserted after DETR Decoder Layer 1 following an *anchor-then-differentiate* design over a shared probing kernel (**Shared $F$**): **RTR** ($\mathcal{L}_{\text{bind}}$) anchors attention onto target spans, **DQR** regularizes dominant slots during training (zero inference cost), and **GSD** separates co-active slot features.
- **Stage 2 — Decoupled GEQ & Fusion (`+1.58M` / `+2.11M`)**: Freezes Stage 1, reads hierarchical Multimodal Encoder memories via a learnable **Global Event Query (GEQ)**, and fuses global ($p_{\text{geq}}$) and local ($p_{\text{dmma}}$) scores via validation-fitted non-negative logistic regression ($C{=}0.01$).
- **Scope**: 9 DETR backbones on **Soccer-GMR** (`moment_detr`, `qd_detr`, `eatr`, `uvcom`, `bam_detr`, `bm_detr`, `sim_detr`, 2-stage `amr`, `cg_detr`), cross-domain **QV-M²-GMR** (17 splits / 5 ID–OOD tiers), and non-DETR **FlashVTG-GMR**.

### Main Results Summary (Soccer-GMR, 9-Backbone Macro, %)

| Method | Std mAP | Std M.AP | Std N-Acc | Std G@1 | Std G-AUC | Full mAP | Full M.AP | Full N-Acc | Full G@1 | Full G-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 15.23 | 16.75 | 33.76 | 26.22 | 35.51 | 13.62 | 12.51 | 35.99 | 26.28 | 34.13 |
| + DMMA | **18.18** | **19.81** | 38.01 | 29.51 | 37.02 | **16.76** | **15.63** | 41.79 | 29.98 | 35.76 |
| **UniGMR** | **18.18** | **19.81** | **42.82** | **31.70** | **37.06** | **16.76** | **15.63** | **46.18** | **31.95** | **35.96** |

Full per-backbone, ablation, transfer, MLLM, latency, and query-style tables are available in [`results/`](results/).

---

## Repository Structure

```text
UniGMR/
├── assets/                  # Framework figure
├── configs/                 # Table S1 per-backbone configs, experiment overrides & val fusion JSONs
├── results/                 # Paper CSV tables (Tables 1–3, S2–S8) & 148-checkpoint SHA-256 manifest
├── scripts/                 # Symlink setup, checkpoint verification & table/figure runners
├── src/unigmr/              # Unified package (modules, 9 DETR backbones, training, evaluation, qvm2, flashvtg, mllm, features, cli)
├── tests/                   # Unit, config, hygiene, checkpoint compatibility & GPU parity tests
└── reproduce.sh             # Unified CLI & reproduction wrapper
```

---

## Quick Start

### 1. Environment

Reference environment: Linux `x86_64`, Python 3.10, PyTorch 2.6.0 (`cu124`), torchvision 0.21.0.

```bash
git clone -b unigmr-clean https://github.com/chinagalaxy2002/UniGMR.git
cd UniGMR

python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[viz,test]"
# Or use an existing environment: pip install -r requirements.txt && export UNIGMR_PYTHON="$(which python)"
```

### 2. Datasets & Checkpoints (Symlinked via `UNIGMR_ASSETS`)

Large binary assets (`data/`, `checkpoints/`, `recorded/`) stay outside Git and are linked via [`scripts/setup_symlinks.sh`](scripts/setup_symlinks.sh):

```bash
# Option A: Link an existing local asset directory
export UNIGMR_ASSETS="/path/to/unigmr_assets"
./reproduce.sh setup "$UNIGMR_ASSETS"
```

To download pre-extracted features and checkpoints into `$UNIGMR_ASSETS` (install `gdown` and `zstd` if needed):

```bash
export UNIGMR_ASSETS="${UNIGMR_ASSETS:-$PWD}"
DL="$PWD/../unigmr_downloads"
mkdir -p "$UNIGMR_ASSETS" "$DL/data" "$DL/bundle" "$DL/addendum"

# 1) Soccer-GMR labels & CLIP+SlowFast features (~2.05 GiB) from latest GitHub Release
gh release download --repo chinagalaxy2002/UniGMR \
  --pattern 'unigmr-data-*.tar.zst' --pattern 'unigmr-data-SHA256SUMS' --dir "$DL/data"
(cd "$DL/data" && sha256sum --check unigmr-data-SHA256SUMS && \
  for f in unigmr-data-*.tar.zst; do tar --zstd -xf "$f" -C "$UNIGMR_ASSETS"; done)

# 2) Pretrained checkpoints + QV-M² eval splits + archived MLLM shards (Google Drive)
gdown --folder "https://drive.google.com/drive/folders/1sIk8akwI35MIrdamGIOT8HmCSF_se4PT" -O "$DL/bundle"
gdown --folder "https://drive.google.com/drive/folders/16l8MLx1Qo_RjLy4kweBSwAEuuHoZ1Qob" -O "$DL/addendum"
(cd "$DL/bundle" && sha256sum --check SHA256SUMS && \
  for f in unigmr-*.tar.zst; do tar --zstd -xf "$f" -C "$UNIGMR_ASSETS"; done)
(cd "$DL/addendum" && sha256sum --check SHA256SUMS && \
  tar --zstd -xf unigmr-checkpoints-saqd-8bb-addendum-20261209.tar.zst -C "$UNIGMR_ASSETS")

./reproduce.sh setup "$UNIGMR_ASSETS"
./reproduce.sh verify --sha256 --quick-parity
```

- All **148 checkpoints** are SHA-256 indexed in [`results/checkpoints_manifest.csv`](results/checkpoints_manifest.csv) (131 hosted in the two Google Drive bundles above; 17 two-stage `amr` checkpoints are marked `pending-upload` and retrainable via the AMR commands below; optional 5.7 GiB QV-M² training feature bank: [Google Drive](https://drive.google.com/drive/folders/1hC7QfyjQDTy9A9ma_DtsCHSGL8738XzS)).

---

## Reproducing Paper Tables & Figures

Adjust `--devices` and `--jobs-per-device` to match your GPUs (e.g., `--devices cuda:0 --jobs-per-device 2` on 1 GPU, or `--devices cuda:0,cuda:1 --jobs-per-device 4` on 2 GPUs).

| Target | Reference CSV | Command |
| :--- | :--- | :--- |
| **Table 1** (9-BB Soccer-GMR) | [`table1_soccer_gmr_9bb.csv`](results/table1_soccer_gmr_9bb.csv) | `./reproduce.sh table1 --devices cuda:0,cuda:1 --jobs-per-device 4 --output runs/table1 --verify` |
| **Table 2(a)** (9-BB $2^3$ DMMA) | [`table2a_dmma_ablation_9bb.csv`](results/table2a_dmma_ablation_9bb.csv) | `./reproduce.sh table2 --part 2a --main-preds runs/table1 --devices cuda:0,cuda:1 --jobs-per-device 4 --verify` |
| **Table 2(b) & S2** (Capacity / $\mathcal{L}_{\text{bind}}$) | [`table2b_s2_capacity_lbind_3bb.csv`](results/table2b_s2_capacity_lbind_3bb.csv) | `./reproduce.sh table2 --part 2b --main-preds runs/table1 --devices cuda:0,cuda:1 --jobs-per-device 4 --verify` |
| **Table 3(a) & S8** (QV-M²-GMR) | [`table3a_s8_qvm2_gmr.csv`](results/table3a_s8_qvm2_gmr.csv) | `./reproduce.sh table3 --part qvm2 --devices cuda:0,cuda:1 --jobs-per-device 3 --verify` |
| **Table 3(b)** (FlashVTG-GMR) | [`table3b_flashvtg_gmr.csv`](results/table3b_flashvtg_gmr.csv) | `./reproduce.sh table3 --part flashvtg --devices cuda:0 --verify` |
| **Table S3(a) & Fig. 3(a)** (`-SA+QD`, Oracle) | [`table_s3_diagnostics.csv`](results/table_s3_diagnostics.csv) | `./reproduce.sh supp-diagnostics --part s3a --main-preds runs/table1 --devices cuda:0,cuda:1 --jobs-per-device 4 --verify` |
| **Table S3(b)** (3-BB Probing) | [`table_s3_diagnostics.csv`](results/table_s3_diagnostics.csv) | `./reproduce.sh supp-diagnostics --part s3b --devices cuda:0,cuda:1 --jobs-per-device 4 --verify` |
| **Table S4 & Fig. 3(b)** (Stage-2 GEQ / Joint FT) | [`table_s4_geq_fusion_9bb.csv`](results/table_s4_geq_fusion_9bb.csv) | `./reproduce.sh supp-diagnostics --part s4 --main-preds runs/table1 --devices cuda:0,cuda:1 --jobs-per-device 4 --verify` |
| **Table S5** (Video MLLMs) | [`table_s5_video_mllm.csv`](results/table_s5_video_mllm.csv) | `./reproduce.sh supp-benchmarks --part s5 --main-preds runs/table1 --verify` |
| **Table S6** (3-Stage Latency) | [`table_s6_latency.csv`](results/table_s6_latency.csv) | `./reproduce.sh supp-benchmarks --part s6 --devices cuda:0 --verify` |
| **Table S7** (Query-Style Robustness) | [`table_s7_query_style_9bb.csv`](results/table_s7_query_style_9bb.csv) | `./reproduce.sh supp-benchmarks --part s7 --main-preds runs/table1 --devices cuda:0,cuda:1 --jobs-per-device 4 --verify` |
| **Fig. 1, Fig. 3 & Fig. S1** | [`results/`](results/) | `./reproduce.sh figures --figures all --results-dir results --output runs/figures --device cuda:0` |

Single-model evaluation & utilities:

```bash
./reproduce.sh eval    --backbone bam_detr --method unigmr --splits val test_standard test_full --device cuda:0
./reproduce.sh eval    --backbone amr      --method unigmr --splits val test_standard test_full --device cuda:0
./reproduce.sh latency --backbones moment_detr cg_detr sim_detr bam_detr --device cuda:0
```

---

## Training from Scratch

All checkpoints, fusion weights, and thresholds are selected strictly on validation (`test_used=False`) using the per-backbone schedules in [`configs/backbones/`](configs/backbones/).

```bash
# 1. Stage 1 (8 standard DETR backbones: Baseline & +DMMA)
for bb in moment_detr qd_detr cg_detr sim_detr eatr bm_detr bam_detr uvcom; do
  ./reproduce.sh train --backbone "$bb" --method baseline --device cuda:0 --output "runs/retrain/stage1/$bb/baseline"
  ./reproduce.sh train --backbone "$bb" --method dmma     --device cuda:0 --output "runs/retrain/stage1/$bb/dmma"
done

# 2. Stage 2 Frozen GEQ & Joint FT (omit --stage1-checkpoint to use archived checkpoints/)
for bb in moment_detr qd_detr cg_detr sim_detr eatr bm_detr bam_detr uvcom; do
  ./reproduce.sh train --backbone "$bb" --method baseline-geq --stage1-checkpoint "runs/retrain/stage1/$bb/baseline/best.pt" --device cuda:0 --output "runs/retrain/stage2_geq/$bb/baseline"
  ./reproduce.sh train --backbone "$bb" --method dmma-geq     --stage1-checkpoint "runs/retrain/stage1/$bb/dmma/best.pt"     --device cuda:0 --output "runs/retrain/stage2_geq/$bb/dmma"
  ./reproduce.sh train --backbone "$bb" --method joint-ft     --stage1-checkpoint "runs/retrain/stage1/$bb/dmma/best.pt"     --device cuda:0 --output "runs/retrain/joint_ft/$bb"
done

# 3. 2-Stage AMR (pretrain -> distill -> Stage-2 GEQ / Joint FT / Ablations)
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

# 4. Stage-1 Ablations: 2^3 DMMA (Table 2a), Capacity/L_bind (Table 2b/S2), and -SA+QD (Table S3a)
for bb in moment_detr qd_detr cg_detr sim_detr eatr bm_detr bam_detr uvcom; do
  for m in abc-none abc-A abc-B abc-C abc-AB abc-AC abc-BC; do
    ./reproduce.sh train --backbone "$bb" --method "$m" --device cuda:0 --output "runs/retrain_abc/$m/$bb"
  done
  ./reproduce.sh train --backbone "$bb" --method sa_qd --device cuda:0 --output "runs/retrain_saqd/$bb"
done
./reproduce.sh train --backbone sim_detr --method abc-ABC --device cuda:0 --output runs/retrain_abc/abc-ABC/sim_detr
for bb in moment_detr qd_detr bam_detr; do
  for v in mlp_adapter rtr_noloss dmma_noloss baseline_native_lbind; do
    ./reproduce.sh train --backbone "$bb" --method "$v" --device cuda:0 --output "runs/retrain_cap/$v/$bb"
  done
done

# 5. Cross-Domain QV-M²-GMR & Non-DETR FlashVTG-GMR
for bb in moment_detr cg_detr sim_detr; do
  python -m unigmr.qvm2.train_stage1 --backbone "$bb" --method baseline --exp-root runs/qvm2_gmr --device cuda:0
  python -m unigmr.qvm2.train_stage1 --backbone "$bb" --method dmma     --exp-root runs/qvm2_gmr --device cuda:0
  python -m unigmr.qvm2.train_stage2 --backbone "$bb" --method baseline --exp-root runs/qvm2_gmr --device cuda:0
  python -m unigmr.qvm2.train_stage2 --backbone "$bb" --method dmma     --exp-root runs/qvm2_gmr --device cuda:0
done
python -m unigmr.flashvtg.runner all --device cuda:0 --output runs/retrain_flashvtg
```

---

## License

Released under the [MIT License](LICENSE). Vendored backbones and feature utilities retain their upstream licenses ([Backbone Provenance](src/unigmr/backbones/SOURCE_MANIFEST.json), [FlashVTG License](src/unigmr/flashvtg/LICENSE), [Feature Notices](src/unigmr/features/UPSTREAM.md)).
