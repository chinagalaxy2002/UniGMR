# QV-M²-GMR negative-query rotations

Use the rotation study to measure how changes in the negative-query population affect a frozen model. Every rotation contains the same 320 positive test queries (78 single-target and 242 multi-target), plus 320 negatives. Four deterministic draws are made for each ID/OOD composition: 320/0, 240/80, 160/160, 80/240, and 0/320. The draws use seeds 2026112300 through 2026112319 and are shared by both methods.

The eligibility unit is the (QVHighlights clip ID, normalized query text) pair. Candidate negatives come from the In-Domain and Out-of-Domain files supplied by Moment of Untruth. The procedure excludes train and validation pairs and all known QV-M² positive pairs. Rotations can reuse a clip with a different query. The original fixed ID test uses disjoint train, validation, and test clip IDs and provides the principal held-out comparison.

The historical 20 rotations use 349 unique ID negatives and 2,717 unique OOD negatives out of eligible pools of 349 and 8,780. Their union has 3,386 distinct query IDs. The labels, model weights, videos, and feature files are generated or obtained separately from the code. The repository includes SHA-256 digests for verifying exact reconstruction.

## Generate labels and features

Run the main QV-M²-GMR data preparation first. Set `work` to its working directory, `positive_labels` to the original QV-M² annotation directory, and `mou` to the Moment of Untruth repository or its QVHighlights annotation directory. The feature root `qv_features` contains the official QVHighlights `vid_clip` and `vid_slowfast` directories. The CLIP weight path is `clip_weights`.

```bash
rotation="$work/rotation20"
./reproduce.sh qvm2 rotation-prepare \
  --work-root "$work" --positive-labels "$positive_labels" --mou-root "$mou" \
  --verify-reference

./reproduce.sh qvm2 features prepare --work-root "$work" \
  --labels "$rotation/union.jsonl" --output "$rotation/features" \
  --qv-features "$qv_features" --clip-weights "$clip_weights" \
  --reuse-text "$work/data/features"
./reproduce.sh qvm2 features worker --work-root "$work" --output "$rotation/features" --device cpu --batch-size 16
./reproduce.sh qvm2 features verify --work-root "$work" --output "$rotation/features"
```

The generated directory contains `manifest.json`, `sets/test_01.jsonl` through `sets/test_20.jsonl`, `union.jsonl`, and the prepared features. With `--verify-reference` the label and union digests must match the original protocol. Text features reuse verified exact-query matches when available. Historical unmatched rotation queries used batched CPU float32 encoding. GPU extraction or differences in reusable features can yield small numeric differences while retaining the same encoder and input labels.

## Run the paired evaluation

The default evaluation uses the completed Stage 1 and GEQ runs under `$work/runs`. It recomputes local predictions once per model on the union and evaluates all 20 sets from those predictions. When GEQ is enabled, it also scores the union with the frozen verifier and attaches the GEQ scores to the same Stage-1 localization predictions. Fusion and all R85 thresholds are fitted on the original validation predictions and held fixed on the test sets. Fixed ID test scores come from the saved predictions of each completed run.

Run a fresh process per backbone to keep the vendored native namespaces isolated.

```bash
for backbone in moment_detr bm_detr cg_detr sim_detr qd_detr eatr bam_detr uvcom; do
  ./reproduce.sh qvm2 rotation-eval --work-root "$work" --backbone "$backbone" --device cpu || exit
done
```

Use `--device cuda:0` for GPU inference or `--stage1-only` to evaluate completed Stage-1 runs before GEQ finishes. Each invocation checks the recorded checkpoint hashes and checks that each verifier head was trained from the exact Stage-1 checkpoint being scored.

Outputs are under `$work/rotation20/results/<backbone>/`.

| Output | Contents |
|---|---|
| `paired.csv` | Per-rotation Baseline, DMMA and paired difference for Stage-1 metrics |
| `stage1_primary.csv` | Multi.AP and mR+@3 on the shared positive set and AUROC by negative composition |
| `geq.csv` | Local, GEQ-only, and fused operating-point metrics plus Oracle G-mIoU@1 |
| `geq_composition.csv` | Mean and range across four draws per ID/OOD composition |
| `*_fixed_diagnostics.json` | Paired 95% clip-bootstrap intervals and decision-flip counts on the fixed ID split |
| `*_validation_parameters.json` | Fitted non-negative fusion weights and validation-derived operating points |
| `evaluation_inputs.json` | Checkpoint and manifest hashes for the run |

For localization, report mR+@3 and Multi.AP once per model. Shared positive annotations make these conditional metrics invariant to the negative draws. For existence classification, report AUROC and both observed recall and specificity at the validation-derived R85 threshold. The GEQ analysis holds the local windows fixed, measures recoverable gating loss as Oracle minus Local G-mIoU@1, and measures the gain actually recovered as Fusion minus Local G-mIoU@1. A small gap can constrain possible gains. A wide paired interval represents uncertainty under the available test clips. The four-draw ranges describe sensitivity to negative composition because draws reuse positives and may overlap in negatives.
