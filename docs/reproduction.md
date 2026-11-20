# Reproduction

Python 3.10+ is required. The reference detector environment used PyTorch 2.6, torchvision 0.21, NumPy 2.2, and scikit-learn 1.7. Install the package with `python -m pip install -e .`. Select a PyTorch build appropriate for your CUDA runtime.

## Published results

`./reproduce.sh report` renders the eight-backbone macro summary directly from the committed CSV. [Result tables](../results/tables/) · [Table audit](../results/table_replay_audit.csv) · [Fusion audit](../results/appendix_fusion_audit.csv)

## Local inputs

Set `UNIGMR_ASSETS` to your local assets directory. It follows this structure.

```text
UNIGMR_ASSETS/
├── checkpoints/
│   └── <paths listed in results/checkpoints.csv>
├── data/
│   ├── labels/
│   │   └── <split>.jsonl
│   ├── SoccerGMR_release_data_20261113/
│   │   ├── MANIFEST.json
│   │   └── features/{Standard,Full}/{clip,slowfast,clip_text}/
│   └── query_style_text_features/
│       ├── manifest.csv
│       └── <style>/{clip,slowfast,clip_text}/
├── evidence/     # required for archived prediction and table replays
└── recorded/     # required for archived prediction and table replays
```

The eight label splits and their expected SHA-256 values are in the [split manifest](../results/data_splits.csv). Each video feature uses the video ID stem as its filename. Text features use `qid<id>.npz`. The four query styles use the Standard video features with style-specific text features. For a specific table and backbone, consult the [checkpoint-to-table mapping](../results/table_methods.csv). `verify --sha256` checks local inputs against the expected hashes.

## Inference, training, and calibration

```bash
./reproduce.sh infer --backbone uvcom --method baseline \
  --split test_standard question --device cuda:0

./reproduce.sh infer --backbone bm_detr --method abc-ABC \
  --split test_standard test_full --device cuda:0

./reproduce.sh train --backbone moment_detr --method dmma --device cuda:0
./reproduce.sh train --backbone moment_detr --method dmma-geq --device cuda:0
```

- `baseline` resolves the main-table weights, including the longer BM-DETR and UVCOM runs. `baseline-original` resolves the original weights used in the GEQ and A/B/C comparisons. The A/B/C Base column uses the native ungated mAP from the main-table Baseline weights. The full ABC column uses the main-table DMMA weights. Reduced masks keep their individual single-stage checkpoints.
- `baseline-geq` and `dmma-geq` load the respective frozen localization model and validation-AUROC-selected head. During training, the runner tracks BCE and AUROC in the same run, saves both selected heads, and stops when both metrics have been stale for 20 epochs or training reaches 200 epochs.
- `unigmr` uses the archived fusion parameters. The query-style results use the same fusion configuration as the main table. The metrics JSON includes the fusion AUC and the additional Platt-calibrated AUC.
- With the archived prediction inputs present, `operating-points` recomputes R85, R90, Youden, ECE, and Platt metrics. `fusion --uvcom-r85` also reruns the non-negative fusion and the UVCOM video-grouped sweep. `appendix-fusion` and `mllm` replay the corresponding archived results.
- Commands write to `runs/` by default. Use `--help` on a command for its arguments.

## Provenance

The [training budgets](../results/training_budgets.csv) record the actual epoch limits, stopping rules, and selected epochs. Test localization influenced the choice of six historical Stage 1 DMMA continuation checkpoints. GEQ heads and fusion were selected or fitted on validation data.

Full ABC and the Baseline reference were rescored with the main-table checkpoints. Comparisons against reduced masks include differences in the archived training budgets. The non-negative UVCOM fit uses an intercept of 0.321 at three-decimal precision. [A/B/C audit](../results/abc_aligned_table1_checkpoints.csv) · [Fusion audit](../results/appendix_fusion_audit.csv)

The three specialist video MLLM metrics were verified from saved predictions. TimeChat, TRACE, Qwen3-VL and the QVHighlights/Charades-STA comparison are literature results. [External result status](../results/external_mllm.csv)

The Baseline + GEQ heads for BM-DETR and UVCOM use the same frozen localization checkpoints as the main table. [Aligned scores](../results/table2_per_backbone_aligned.csv)

The current DETR timing uses the main-table DMMA, GEQ, and fusion on an RTX 3090 with batch size one and inputs already on the GPU. [Matched timing](../results/unigmr_aligned_latency.csv)
