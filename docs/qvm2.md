# Reproduce QV-M²-GMR in UniGMR

The Soccer-GMR commands documented in the main README use the original Standard and Full-Decodable assets. QV-M²-GMR uses the same eight backbone implementations, DMMA, and GEQ in this checkout, with a separate data root and evaluation protocol. This extension evaluates training on the target domain and testing on held-out video–query pairs.

## 1. Prepare assets

Install the [repository environment](../README.md#environment). Download the QV-M² annotations, the Moment of Untruth QVHighlights negatives, and the official QVHighlights CLIP and SlowFast video feature banks. Follow the [dataset and feature guide](qvm2_data.md) for exact paths, feature provenance, setup commands, and hashes. Inputs and generated files can live outside the checkout.

```text
WORK/
├── data/
│   ├── annotations/                   # train.jsonl, val.jsonl, test.jsonl, audit
│   └── features/                      # clip, slowfast, clip_text, extraction metadata
├── runs/
│   ├── stage1/<backbone>/<method>/     # Baseline or DMMA predictions and weights
│   └── stage2/<backbone>/<method>/     # GEQ predictions and weights
├── checkpoint_backups/                # Optional epoch archives
├── logs/
├── results/
└── rotation20/                        # Optional twenty-split test and results
```

## 2. Train and score all eight backbones

```bash
WORK=/absolute/path/to/qvm2-work
./reproduce.sh qvm2 train --work-root "$WORK" --devices cuda:0 cuda:1
```

This trains Baseline and DMMA for Moment-DETR, CG-DETR, Sim-DETR, EaTR, QD-DETR, BM-DETR, BAM-DETR, and UVCOM. Each backbone runs in its own process. The default is one concurrent job per device. `--group original` selects the first three and `--group additional` selects the other five. `--phase stage1`, `--phase stage2`, and `--phase summary` run individual steps. Use `--archive-epochs` if you need frozen epoch weights for alternative validation-based checkpoint selection.

- **Stage 1** uses ten query slots for all backbones. The clipped and filtered annotations retain queries with at most ten GT windows. Train with seed 2023, batch size 8, learning rate 3e-5, weight decay 1e-4, 260 epochs maximum and patience 50. Select by validation mAP.
- **Stage 2** freezes the Stage 1 model and trains the GEQ head for up to 200 epochs with patience 20. Select by validation AUROC. The evaluator uses the exact Stage 1 proposal list for every existence-score variant. Fit non-negative L2 logit fusion and R85/R90 operating thresholds on validation predictions.
- **Fixed test** contains 320 positive queries (78 single, 242 multiple) and 320 in-domain negative queries. Report conditional multi-target coverage and localization separately from existence discrimination and gated retrieval. The full pipeline writes JSON, CSV, and Markdown results under `WORK/results`. For all eight backbones, `fixed_primary_8backbones.csv` reports conditional localization and the paired Local/Fusion comparison.

Individual runs use the same code:

```bash
./reproduce.sh qvm2 stage1 --exp-root "$WORK" --backbone cg_detr --method dmma --device cuda:0 --resume
./reproduce.sh qvm2 stage2 --exp-root "$WORK" --backbone cg_detr --method dmma --device cuda:0 --resume
```

## 3. Test independently from training

The checkpoint test command reads Stage 1 and GEQ `best.pt` from the layout above, verifies the GEQ checkpoint records the Stage 1 checkpoint hash, and regenerates validation and test predictions. It writes replay results separately under `WORK/results/checkpoint_test/`. Add `--stage1-only` to score a Stage 1 checkpoint by itself.

```bash
for backbone in moment_detr cg_detr sim_detr eatr qd_detr bm_detr bam_detr uvcom; do
    for method in baseline dmma; do
        ./reproduce.sh qvm2 test --work-root "$WORK" --backbone "$backbone" --method "$method" --device cuda:0 || exit
    done
done
./reproduce.sh qvm2 summarize --exp-root "$WORK" --group all
```

Use `summarize` for the saved predictions from the original training directories. If you have only copied checkpoint files, use the per-model replay metrics. For an additional sensitivity analysis with frozen weights, see the [twenty-split rotation guide](qvm2_rotation.md). After preparing and verifying its feature bank, pass `--with-rotations` to the suite to run the analysis after the fixed-test summary. For completed runs, use `--phase summary --with-rotations`.

For paper reporting, use fixed-positive **mR+@3** and **Multi.AP** for DMMA. For GEQ, use **Local vs Fusion R85 G-mIoU@1**, actual test TPR/TNR, and AUROC with the same candidate windows. The difference between oracle existence gating and local R85 gating quantifies the recoverable gate loss at that operating point. The difference between Fusion and Local quantifies the gain actually obtained. The public checkout supplies the code and recipes. Training and replay produce the checkpoints and numbers on the local work root.
