<div align="center">

# UniGMR

**Unified Existence Decoupling and Query Decollapsing for Generalized Moment Retrieval**

Locate every relevant moment in a video and reject queries whose events never occur.

[Results](#paper-results) · [Environment](#environment) · [Data and features](#data-and-feature-extraction) · [Training](#training) · [Testing](#checkpoint-inference-and-testing) · [Script index](#script-index) · [QV-M²-GMR](#qv-m²-gmr)

<img src="assets/fig2_unigmr_framework.png" width="900" alt="UniGMR architecture showing DMMA, a frozen localization backbone with GEQ, and calibrated local-global fusion">

</div>

## Method

1. **Decollapsing Multi-Moment Adapter (DMMA)** diversifies decoder slots before proposal generation. Stage 1 outputs continuous temporal proposals and a local event-presence score.
2. **Global Event Query (GEQ)** learns a global presence score over text and multi-layer encoder memories while Stage 1 stays frozen. Non-negative fusion combines the global and local logits using Standard validation queries.

[DMMA implementation](src/soccergmr/modules/interlayer_bind.py) · [GEQ implementation](src/soccergmr/geq.py) · [Published fusion parameters](fusion/)

## QV-M²-GMR

The same repository also supports the QV-M²-GMR extended evaluation. Use `./reproduce.sh qvm2` to rebuild the splits from public annotations, prepare CLIP text features, and train or test Baseline, DMMA, and frozen GEQ across all eight backbones. The QV experiments use their own work directory.

[QV-M²-GMR reproduction](docs/qvm2.md) · [Data and feature preparation](docs/qvm2_data.md) · [Twenty-split analysis](docs/qvm2_rotation.md)

## Paper results

Eight-backbone macro averages in percent. R85 uses a validation threshold targeting at least 85% positive recall. Standard has 1,036 test queries and Full-Decodable has 2,970.

| Split | Method | mAP ↑ | AUROC ↑ | R85 G-mIoU@1 ↑ | Cal. G-mIoU@1 AUC ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard | Baseline | 15.82 | 75.28 | 26.89 | 35.66 |
| Standard | + DMMA | **18.64** | 76.27 | 29.97 | 37.18 |
| Standard | **UniGMR** | **18.64** | **76.77** | **31.35** | **37.24** |
| Full-Decodable | Baseline | 14.22 | 80.17 | 26.08 | 34.04 |
| Full-Decodable | + DMMA | **16.83** | 79.71 | 29.70 | 35.77 |
| Full-Decodable | **UniGMR** | **16.83** | **81.51** | **30.98** | **35.93** |

DMMA raises multi-target mAP from **16.43 to 20.26** on Standard and from **12.99 to 16.00** on Full-Decodable. UniGMR preserves those localization scores. With FlashVTG-GMR, Stage 2 raises Full-Decodable AUROC from **82.39 to 82.54** while mAP stays at **21.85**.

[Full results report](results/REPORT.md) · [Final paper tables](results/tables/) · [Checkpoint and table mapping](results/table_methods.csv)

## Environment

The reference bundle targets Linux x86_64 with Python 3.10, PyTorch 2.6, torchvision 0.21 and CUDA 12.4. Training and GPU timing require a compatible NVIDIA driver. Install from the root of the local delivery directory.

```bash
./setup_environment.sh --offline
./reproduce.sh verify --sha256
./reproduce.sh report
```

For a public GitHub clone, use `./setup_environment.sh --online` with Python 3.10. The offline delivery includes the Python runtime, dependency wheels, feature encoders and FFmpeg under `.runtime/`. `reproduce.sh` uses `.venv/bin/python` automatically. To use an existing environment, set `SOCCERGMR_PYTHON` to its Python executable.

[Installer](setup_environment.sh) · [Environment guide](environment/README.md) · [Pinned environment](environment/requirements-linux-x86_64-cu124.lock) · [PyTorch installation reference](https://docs.pytorch.org/get-started/previous-versions/)

## Data and feature extraction

### Use the prepared paper inputs

The delivery root is the default `UNIGMR_ASSETS`. Set that variable to point a GitHub clone to a separately prepared asset bundle.

```text
UNIGMR_ASSETS/
├── checkpoints/                           # Stage 1, GEQ, ablation and FlashVTG weights
├── data/
│   ├── labels/                            # Standard train/val/test, Full-Decodable test and four styles
│   ├── SoccerGMR_release_data_20261113/    # CLIP, SlowFast and text arrays
│   └── query_style_text_features/         # Style-specific text with shared Standard video arrays
├── evidence/                              # Fusion inputs and provenance
└── recorded/                              # Archived predictions for exact replays
```

Keep the code checkout and asset root separate when you do not want large model and feature files inside the Git checkout. The asset tree mirrors the paths in `results/checkpoints.csv` and `results/data_splits.csv`; preserve these directory names when downloading or copying files. Extract each GitHub data archive at the asset root, then copy the Drive `checkpoints/` tree there. `recorded/` and `evidence/` are included in the full local delivery for archived analysis commands.

For raw-video feature extraction, arrange your inputs like this before running `features prepare`. Keep the benchmark video IDs in filenames so each label's `vid` resolves to the matching clip. The feature script writes its own manifests, filtered labels, and sharded outputs under the `--output` directory.

```text
inputs/
├── Full/
│   ├── train.jsonl
│   ├── val.jsonl
│   └── test.jsonl
└── videos/
    ├── WC2022-GMR/<video_id>.<mp4|mkv|...>
    ├── SportsMoments-GMR/<video_id>.<mp4|mkv|...>
    └── SoccerReplay-GMR/<video_id>.<mp4|mkv|...>

runs/features_full/                    # Created by the extraction commands
├── labels/{train,val,test}.jsonl
├── clip/<video_id>.npz
├── slowfast/<video_id>.npz
├── clip_text/qid<id>.npz
└── .extraction/                       # Shard manifests and verification record
```

The bundled features let you reproduce the reported training and inference without raw video. Raw videos are only needed to regenerate video features. Follow [the feature guide](docs/features.md) for the required source annotations, encoder files, preprocessing and extraction checks.

```bash
# Set this for a separate checkout using the prepared asset bundle.
export UNIGMR_ASSETS=/absolute/path/to/UniGMR-assets
./reproduce.sh verify --sha256
```

Download the paper-matched labels and features from GitHub Releases. Add the `checkpoints/` directory from Google Drive to the same asset root. Drive downloads use the folder's access permissions.

[Paper labels and features](https://github.com/chinagalaxy2002/UniGMR/releases/tag/icme-reproduction-20261121.2) · [92 paper checkpoints](https://drive.google.com/drive/folders/15Iox_5rA0TY_BsLzvHNmkcw8LQNW_nGM) · [Download and verification commands](docs/reproduction.md#download-paper-assets) · [Checkpoint hashes](results/checkpoints.csv) · [Split hashes](results/data_splits.csv)

### Extract Full-Decodable features from raw videos

Place the Full label JSONLs in `inputs/Full` and the corresponding raw clip files under `inputs/videos`. Filenames must match the video ID stem in the labels. The extraction script applies the paper's 16 recorded video exclusions, keeps positive and negative queries, and writes to a fresh output directory. The paper trained on the prepared Standard features and evaluated on newly extracted Full-Decodable features.

```bash
./reproduce.sh features prepare --labels-dir inputs/Full --video-root inputs/videos \
  --output runs/features_full --shards 2
./reproduce.sh features worker --output runs/features_full --shard 0 --device cuda:0
./reproduce.sh features worker --output runs/features_full --shard 1 --device cuda:1
./reproduce.sh features verify --output runs/features_full
```

Run the two workers in separate terminals to use both GPUs concurrently. For a one-video pilot, add `--split test --limit-videos 1` and set `--shards 1` in a separate output directory. To extract text only, put the target JSONL at `inputs/verbose/test.jsonl` and run the same worker and verify commands on the text run.

```bash
./reproduce.sh features prepare --labels-dir inputs/verbose --split test \
  --text-only --output runs/features_verbose
./reproduce.sh features worker --output runs/features_verbose --device cuda:0
./reproduce.sh features verify --output runs/features_verbose
```

The extractor uses two-second clips, 224-pixel preprocessing, CLIP ViT-B/32 at 0.5 fps, and SlowFast R50 at 30 fps. SlowFast uses current-batch BatchNorm statistics in chronological batches of 45 clips from one video. The worker preserves encoder state and records per-file hashes. The verification command checks trimmed visual pairs, text shapes, label hashes and worker completion.

```bash
# Use the regenerated Full-Decodable bank with the existing paper labels.
UNIGMR_FULL_FEATURES="$PWD/runs/features_full" ./reproduce.sh infer \
  --backbone moment_detr --method unigmr --split test_full \
  --device cuda:0 --output runs/regenerated_full_inference
```

[Extraction protocol and encoder hashes](results/feature_extraction/full_decodable.json) · [Data preparation and feature guide](docs/features.md) · [Extraction source](repro/features.py)

## Training

Use an explicit output directory to keep fresh runs and paper checkpoints separate. The default epoch budgets and validation criteria are recorded per configuration. Stage 1 selects on validation mAP. Stage 2 tracks validation AUROC and BCE and publishes both selected heads.

### Train a DETR model and fit its fusion

```bash
out=runs/moment_detr_retrain
./reproduce.sh train --backbone moment_detr --method dmma --device cuda:0 --output "$out"

stage1="$out/moment_detr/dmma/best.pt"
./reproduce.sh train --backbone moment_detr --method dmma-geq \
  --stage1-checkpoint "$stage1" --device cuda:0 --output "$out"

head="$out/moment_detr/dmma-geq/runs/moment_detr/best_auroc.pt"
./reproduce.sh infer --backbone moment_detr --method unigmr \
  --stage1-checkpoint "$stage1" --geq-checkpoint "$head" \
  --split test_standard test_full --device cuda:0 --output "$out/eval"
```

The last command fits non-negative fusion on validation and saves `fusion.json` before scoring the tests. To run the manuscript Stage-1 budget, use `--max-epochs 260 --patience 50`. Use `--max-epochs 1` on both training commands for a one-epoch integration run. To resume an interrupted run, repeat the training command with the same options and append `--resume`.

The training flow follows the method. DMMA first adapts decoder slots to produce more distinct moment proposals and local presence scores. Stage 2 freezes that retriever and trains GEQ to estimate query level event presence from global text and encoder features. Inference combines the local and global presence logits with non-negative weights fitted on validation data. The training commands use the packaged Standard train and validation features, save checkpoints under `runs/`, and select checkpoints from validation metrics. Test splits are scored after training and fusion are set. Historical paper checkpoint selection and budgets are documented in the [training provenance](results/paper_method_training_budgets.csv).

<details>
<summary>Train baselines, ablations and FlashVTG Stage 2</summary>

```bash
./reproduce.sh train --backbone moment_detr --method baseline --device cuda:0
./reproduce.sh train --backbone cg_detr --method abc-AC --device cuda:0

# Train a GEQ head over the packaged Stage-1 checkpoint.
./reproduce.sh train --backbone moment_detr --method baseline-geq --device cuda:0
./reproduce.sh train --backbone moment_detr --method dmma-geq --device cuda:0

# One frozen-GEQ optimization step.
./reproduce.sh train --backbone moment_detr --method dmma-geq --smoke --device cuda:0

# Validate and then run a historical baseline continuation.
./reproduce.sh continue-baseline --backbone bm_detr --dry-run
./reproduce.sh continue-baseline --backbone bm_detr --device cuda:0
./reproduce.sh continue-baseline --backbone uvcom --device cuda:0

# Prepare, train, evaluate and time a new GEQ head on FlashVTG-GMR.
./reproduce.sh flashvtg all --device cuda:0 --output runs/flashvtg_retrain
```

FlashVTG's `prepare`, `smoke`, `train`, `test` and `benchmark` actions can also run individually with the same output directory. The released baseline is the frozen input for FlashVTG Stage 2.

</details>

[Configuration files](configs/) · [Training and selection provenance](results/training_budgets.csv) · [Checkpoint-specific budgets](results/paper_method_training_budgets.csv)

## Checkpoint inference and testing

### Published DETR checkpoints

```bash
./reproduce.sh infer --backbone moment_detr --method unigmr \
  --split test_standard test_full --device cuda:0
./reproduce.sh infer --backbone cg_detr --method abc-AC \
  --split test_standard test_full --device cuda:0
./reproduce.sh infer --backbone uvcom --method unigmr \
  --split test_standard question noun_phrase keyword verbose --device cuda:0
```

<details>
<summary>Run the eight-backbone main table</summary>

```bash
for backbone in moment_detr qd_detr cg_detr sim_detr eatr bm_detr bam_detr uvcom; do
  for method in baseline dmma unigmr; do
    ./reproduce.sh infer --backbone "$backbone" --method "$method" \
      --split test_standard test_full --device cuda:0
  done
done
```

Use `baseline-geq` and `dmma-geq` for frozen-GEQ ablations. For the factorial ablation, use `abc-none`, `abc-A`, `abc-B`, `abc-C`, `abc-BC`, `abc-AC`, `abc-AB`, or `abc-ABC`. A checkpoint-only smoke test can use `--limit 8`.

</details>

### Archive replay, figures and timing

```bash
./reproduce.sh final-tables
./reproduce.sh operating-points
./reproduce.sh fusion --uvcom-r85
./reproduce.sh appendix-fusion
./reproduce.sh mllm --model all --split all
./reproduce.sh threshold-curves --format pdf png
./reproduce.sh threshold-curves --from-predictions
./reproduce.sh flashvtg replay

./reproduce.sh latency --backbone moment_detr --device cuda:0 --output runs/latency
./reproduce.sh flashvtg prepare --published-head
./reproduce.sh flashvtg smoke --published-head --device cuda:0
./reproduce.sh flashvtg test --published-head --device cuda:0
./reproduce.sh flashvtg benchmark --published-head --device cuda:0
```

The FlashVTG source ships with the repository. The replay command evaluates archived predictions on CPU. The Video MLLM replay covers VideoJev-4B, Video-ORA-4B and TimeLens2-4B.

[Detailed reproduction notes](docs/reproduction.md) · [External result provenance](results/external_mllm.csv) · [Figure 4](assets/fig4_threshold_curves.pdf) · [Figure 5](assets/fig5_threshold_curves.pdf)

## Script index

Run these commands from the repository root. Most result-producing commands write to `runs/` and accept a separate `--output`.

| Script | Example command | Output or purpose |
| --- | --- | --- |
| [setup_environment.sh](setup_environment.sh) | `./setup_environment.sh --offline` | Install the pinned environment in `.venv` |
| [reproduce.sh](reproduce.sh) | `./reproduce.sh --help` | List the runnable entry points |
| [verify.py](repro/verify.py) | `./reproduce.sh verify --sha256` | Verify paper inputs and feature coverage |
| [features.py](repro/features.py) | `./reproduce.sh features --help` | Prepare labels, extract features and verify the new bank |
| [training.py](repro/training.py) | `./reproduce.sh train --backbone moment_detr --method dmma` | Stage 1, frozen GEQ and ablation checkpoints |
| [continue_baseline.py](repro/continue_baseline.py) | `./reproduce.sh continue-baseline --backbone bm_detr --dry-run` | Validate or resume a historical baseline branch |
| [inference.py](repro/inference.py) | `./reproduce.sh infer --backbone moment_detr --method unigmr` | Predictions and per-split metrics under `runs/inference/` |
| [report.py](repro/report.py) | `./reproduce.sh report` | Print the published eight-backbone macro summary |
| [final_tables.py](repro/final_tables.py) | `./reproduce.sh final-tables` | Recompute the Replace + Platt and DMMA AC results |
| [operating_points.py](repro/operating_points.py) | `./reproduce.sh operating-points` | Per-backbone and macro gating, ECE and Platt scores |
| [fusion.py](repro/fusion.py) | `./reproduce.sh fusion --uvcom-r85` | Fit non-negative fusion and run the optional UVCOM sweep |
| [appendix_fusion.py](repro/appendix_fusion.py) | `./reproduce.sh appendix-fusion` | Check the appendix CV and fusion weight values |
| [threshold_curves.py](repro/threshold_curves.py) | `./reproduce.sh threshold-curves --from-predictions` | Per-threshold CSVs, AUCs and Figures 4 and 5 |
| [flashvtg.py](repro/flashvtg.py) | `./reproduce.sh flashvtg replay` | FlashVTG preparation, training, inference, replay and timing |
| [mllm.py](repro/mllm.py) | `./reproduce.sh mllm --model VideoJev-4B --split full` | Score recorded video-MLLM prediction shards |
| [latency.py](repro/latency.py) | `./reproduce.sh latency --backbone moment_detr --output runs/latency` | Matched DETR inference timing |

[common.py](repro/common.py) defines the shared paths, configuration and checkpoint mappings. [localization.py](repro/localization.py) implements continuous-window export and multi-target scoring for the inference runner. The support scripts below run through the same public entry points.

<details>
<summary>Experiment and evaluation source files</summary>

| Source file | Command |
| --- | --- |
| [GEQ training and selection](experiments/geq_selection_20261119/run.py) | `./reproduce.sh train --backbone moment_detr --method dmma-geq` |
| [Frozen DMMA runner](experiments/frozen_dmma_geq_20261119/stage2.py) · [Prediction support](experiments/frozen_dmma_geq_20261119/testing.py) | `./reproduce.sh train --backbone moment_detr --method dmma-geq` |
| [Frozen baseline runner](experiments/frozen_baseline_geq_20261119/baseline.py) · [Archive support](experiments/frozen_baseline_geq_20261119/archive.py) | `./reproduce.sh train --backbone bm_detr --method baseline-geq` |
| [Threshold fitting and scoring](experiments/geq_operating_points_20261119/metrics.py) | `./reproduce.sh operating-points` |
| [Non-negative fusion](experiments/uvcom_unigmr_audit_20261119/fusion_nonnegative.py) · [UVCOM R85 cross-validation](experiments/uvcom_unigmr_audit_20261119/fusion_r85_cv.py) | `./reproduce.sh fusion --uvcom-r85` |
| [Table evaluation](reproduction/drive_clean_reproduction_20261114/scripts/evaluate_reorganized_tables.py) | `./reproduce.sh flashvtg replay` |
| [Historical fixed-checkpoint runner](reproduction/drive_clean_reproduction_20261114/scripts/run_fixed_inference.py) | Use the current `./reproduce.sh infer --backbone moment_detr --method unigmr` |
| [Video MLLM scorer](code/video_mllm/evaluate_benchmark_results.py) | `./reproduce.sh mllm --model all --split all` |

</details>

## License

UniGMR code is released under the MIT License. The vendored backbones and feature extractors retain their own licenses and notices. [Project license](LICENSE) · [FlashVTG notices](code/flashvtg_gmr_upstream/UPSTREAM.md) · [Lighthouse and CLIP notices](code/feature_extraction/UPSTREAM.md)
