# Reproduction

Run `./setup_environment.sh --offline` from the local delivery, or `./setup_environment.sh --online` from a public checkout. The installer uses Python 3.10 and the pinned CUDA 12.4 environment. The reference environment used PyTorch 2.6, torchvision 0.21, NumPy 2.2, and scikit-learn 1.7. Select a PyTorch build for your CUDA runtime. Set `SOCCERGMR_PYTHON` to select a Python interpreter.

## Results and commands

| Paper result | Entry point |
| --- | --- |
| Table I, eight-backbone summary | `./reproduce.sh report`. Run `infer` with `baseline`, `dmma`, and `unigmr` for checkpoint inference |
| Table II and the Verbose ablation | Run `infer` with `baseline-geq` and `dmma-geq`. Use `final-tables` for the Replace + Platt rows |
| Table III and Figure 3(a) | Read `multitarget` from the `infer` metrics for Baseline and DMMA; inspect the archived [Figure 3(a) scores](../results/fig3a_pred_percent.csv) |
| Tables IV and X, DMMA factorial ablation | Run `infer --method abc-<mask>`. `final-tables` replays the AC column from saved predictions |
| Tables V, IX and XIV, FlashVTG Stage 2 | Use `flashvtg replay` for the archived scores and `flashvtg test --published-head` for fresh inference |
| Tables V and IX, Video MLLMs | Run `mllm` to score the archived VideoJev, Video-ORA, and TimeLens2 predictions |
| Tables VII and VIII, fusion calibration | Run `fusion` to refit the non-negative weights and `appendix-fusion` to compare the archived CV and weight values |
| Table XI, query-style robustness | Set `--split test_standard question noun_phrase keyword verbose` with `infer` |
| Figures 4 and 5 | Run `threshold-curves` from committed points or `threshold-curves --from-predictions` to recompute the thresholds and AUCs |

[Final manuscript tables](../results/tables/) · [Checkpoint-to-table map](../results/table_methods.csv) · [Query-style scores](../results/table11_query_style.csv)

## Paper inputs

Set `UNIGMR_ASSETS` to the root of the prepared reproduction bundle. The commands default to the repository root, so they also work in the local delivery directory.

```text
UNIGMR_ASSETS/
├── checkpoints/                  # paths in results/checkpoints.csv
├── data/
│   ├── labels/<split>.jsonl
│   ├── SoccerGMR_release_data_20261113/
│   │   ├── MANIFEST.json
│   │   └── features/{Standard,Full}/{clip,slowfast,clip_text}/
│   └── query_style_text_features/
│       ├── manifest.csv
│       └── <style>/{clip,slowfast,clip_text}/
├── evidence/                     # metadata and archived prediction ZIPs
└── recorded/                     # prediction exports for script replay
```

Use the public upstream Soccer-GMR sources for dataset and feature access. For exact paper reproduction, use the authors' prepared bundle and match the SHA-256 values in the [checkpoint manifest](../results/checkpoints.csv) and [split manifest](../results/data_splits.csv), including the paper's Full-Decodable subset and query-style text features. Video feature files use the video ID stem. Text feature files use `qid<id>.npz`. The four query styles share Standard video features. [Soccer-GMR annotations and evaluation](https://github.com/dymm9977/generalized-moment-retrieval) · [Upstream feature archive](https://huggingface.co/datasets/diiiA22B9S/Soccer-GMR)

```bash
export UNIGMR_ASSETS=/path/to/unigmr-assets
./reproduce.sh verify --sha256
```

## Download paper assets

The GitHub release provides four archives for Standard features, Full-Decodable features, the four query styles, and the exact label splits. Extract them to the same asset root so the query styles can reuse the Standard video features through their relative links. [Paper data release](https://github.com/chinagalaxy2002/UniGMR/releases/tag/icme-reproduction-20261121.2)

```bash
export UNIGMR_ASSETS="$PWD/../UniGMR-paper-assets"
asset_downloads="$(mktemp -d)"
mkdir -p "$UNIGMR_ASSETS"

gh release download icme-reproduction-20261121.2 --repo chinagalaxy2002/UniGMR \
  --pattern 'unigmr-data-*.tar.zst' --pattern 'unigmr-data-SHA256SUMS' \
  --dir "$asset_downloads"

(
  set -e
  cd "$asset_downloads"
  sha256sum --check unigmr-data-SHA256SUMS
  for archive in unigmr-data-*.tar.zst; do
    tar --zstd -xf "$archive" -C "$UNIGMR_ASSETS"
  done
)
```

Download the `checkpoints/` directory from Google Drive into `UNIGMR_ASSETS`, retaining the subdirectories. The Drive folder includes `checkpoints.csv` and `SHA256SUMS`. The verification command checks every checkpoint and feature against the paper manifests. Archive replay commands also use the `recorded/` and `evidence/` inputs in the local companion bundle. [Paper checkpoints on Google Drive](https://drive.google.com/drive/folders/15Iox_5rA0TY_BsLzvHNmkcw8LQNW_nGM)

```bash
./reproduce.sh verify --sha256
./reproduce.sh infer --backbone moment_detr --method unigmr \
  --split test_standard test_full --device cuda:0
```

## Eight DETR backbones

```bash
./reproduce.sh infer --backbone moment_detr --method unigmr \
  --split test_standard test_full --device cuda:0

./reproduce.sh infer --backbone cg_detr --method abc-AC \
  --split test_standard test_full --device cuda:0

./reproduce.sh train --backbone moment_detr --method dmma --device cuda:0
./reproduce.sh train --backbone moment_detr --method dmma-geq --device cuda:0
```

- `baseline` loads the Table I checkpoints, including the longer BM-DETR and UVCOM runs. `baseline-original` selects the original checkpoints. The default uses continuous timestamps. `--legacy-grid` reproduces the historical two-second export for the first five backbones.
- `baseline-geq` and `dmma-geq` load the frozen retriever and the validation-AUROC head. BM-DETR and UVCOM use heads trained on the corresponding Table I Baseline checkpoints. GEQ training tracks BCE and AUROC and stops when both have been stale for 20 epochs or training reaches 200 epochs.
- `unigmr` applies the archived, validation-fitted per-backbone fusion. `operating-points` replays archived variants. `threshold-curves --from-predictions` uses the continuous Table I baseline windows with the archived presence scores for the five re-exported baselines.
- The full ABC row reuses the Table I DMMA weights. The reduced masks use independently trained checkpoints. For Tables IV and X, rerun each mask with `--method abc-<mask>` using `none`, `A`, `B`, `C`, `BC`, `AC`, `AB`, or `ABC`.
- `latency --backbone <id> --device cuda:0` measures the matched DETR Stage 1, GEQ and fusion on Full-Decodable with batch size one. [Archived RTX 3090 timing](../results/unigmr_aligned_latency.csv)

The [historical training budgets](../results/training_budgets.csv) record fitted runs and selection criteria. Test localization influenced the choice of six historical Stage 1 DMMA continuation checkpoints. GEQ checkpoints and fusion were selected or fitted on validation data. [Checkpoint-specific training provenance](../results/paper_method_training_budgets.csv)

## FlashVTG-GMR Stage 2

The checkout includes the pinned FlashVTG-GMR source. The environment installer provides `nncore==0.4.7`. [Vendored source and license](../code/flashvtg_gmr_upstream/UPSTREAM.md)

```bash
./reproduce.sh flashvtg prepare --published-head
./reproduce.sh flashvtg smoke --published-head --device cuda:0
./reproduce.sh flashvtg test --published-head --device cuda:0
./reproduce.sh flashvtg benchmark --published-head --device cuda:0
```

Set `FLASHVTG_GMR_ROOT` to use a separate compatible model checkout. Use a separate output directory to train a fresh head with `flashvtg all --output runs/flashvtg_retrain`. Training freezes the localization model and fits the fusion on Standard validation at `C=0.01`. The test command exports all six test sets and reports G-mIoU@1 and G-mIoU@3. The paper's rank-1 and rank-3 scores are also reproducible on CPU from the archived validation and test predictions. Run `./reproduce.sh flashvtg replay` with the local asset bundle. In the PyTorch 2.6 verification run, fresh noun-phrase mAP was 24.97 versus the archived 24.99. The prediction replay matched the checked paper metrics at two decimals. [Archived results](../results/flashvtg/) · [FlashVTG paper table](../results/tables/table_supp_flashvtg.tex)

## Archived prediction replay

```bash
./reproduce.sh final-tables
./reproduce.sh threshold-curves --from-predictions
./reproduce.sh flashvtg replay
./reproduce.sh fusion
./reproduce.sh appendix-fusion
./reproduce.sh mllm
```

The Video MLLM command evaluates saved predictions for VideoJev, Video-ORA, and TimeLens2. TimeChat, TRACE, Qwen3-VL and the QVHighlights/Charades-STA comparison use reference results. [External result provenance](../results/external_mllm.csv)

Outputs default to `runs/`. See the [script index](../README.md#script-index) for commands covering environment setup, data preparation, extraction, training and testing.
