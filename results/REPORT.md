# UniGMR results report

The final ICME manuscript evaluates zero-, single- and multi-target queries on Soccer-GMR. All headline scores are percentages. R85 and R90 use Standard validation thresholds targeting at least 85% and 90% positive recall respectively.

[Reproduction commands](../README.md#checkpoint-inference-and-testing) · [Final manuscript tables](tables/) · [Model and dataset provenance](table_methods.csv)

## 1. Main Soccer-GMR results

| Split | Method | mAP ↑ | AUROC ↑ | R85 G-mIoU@1 ↑ | Cal. G-mIoU@1 AUC ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard | Baseline | 15.82 | 75.28 | 26.89 | 35.66 |
| Standard | + DMMA | 18.64 | 76.27 | 29.97 | 37.18 |
| Standard | UniGMR | 18.64 | 76.77 | 31.35 | 37.24 |
| Full-Decodable | Baseline | 14.22 | 80.17 | 26.08 | 34.04 |
| Full-Decodable | + DMMA | 16.83 | 79.71 | 29.70 | 35.77 |
| Full-Decodable | UniGMR | 16.83 | 81.51 | 30.98 | 35.93 |

UniGMR gains 2.82 and 2.61 percentage points in mAP and 4.46 and 4.90 points in R85 G-mIoU@1 on Standard and Full-Decodable. The underlying table covers Moment-DETR, QD-DETR, CG-DETR, Sim-DETR, EaTR, BM-DETR, BAM-DETR and UVCOM. [Table I](tables/table1_main.tex) · [Per-backbone audit](table_replay_audit.csv) · [Differences in percentage points](table1_main_paper_gains_pp.csv)

## 2. Localization and factorial ablations

| Split | Multi-target queries | Multi.AP Baseline | Multi.AP with DMMA | Pred% Baseline | Pred% with DMMA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 160 | 16.43 | 20.26 | 22.27 | 26.64 |
| Full-Decodable | 567 | 12.99 | 16.00 | 20.73 | 25.70 |

| DMMA configuration | Standard mAP ↑ | Full-Decodable mAP ↑ |
| --- | ---: | ---: |
| Baseline | 15.82 | 14.22 |
| Adapter shell | 10.43 | 9.79 |
| RTR | 15.05 | 13.56 |
| GSD | 10.12 | 9.20 |
| DQR | 12.55 | 11.27 |
| GSD + DQR | 9.08 | 8.15 |
| RTR + DQR | 15.02 | 14.15 |
| RTR + GSD | 15.79 | 14.40 |
| Full DMMA | **18.64** | **16.83** |

All eight backbones contribute to each configuration. The CG-DETR RTR + DQR checkpoint yields 18.28 mAP on Standard and 16.55 on Full-Decodable. [Table III](tables/table3_multitarget.tex) · [Table IV](tables/table4_dmma_abc.tex) · [Per-backbone factorial results](tables/table_supp_abc.tex) · [AC replay audit](final_audits/table4_cg_detr_ac_audit.json)

## 3. Event presence and calibration

Stage 2 uses frozen localization proposals. On Full-Decodable, non-negative fusion improves calibration and R85 G-mIoU@1 over GEQ replacement.

| Full-Decodable method | AUROC ↑ | R85 G-mIoU@1 ↑ | Raw ECE ↓ | Cal. G-mIoU@1 AUC ↑ |
| --- | ---: | ---: | ---: | ---: |
| + DMMA | 79.71 | 29.70 | 9.93 | 35.77 |
| + DMMA + GEQ (Replace) | 81.47 | 30.69 | 16.91 | 34.86 |
| + DMMA + GEQ (Replace + Platt) | 81.47 | 30.69 | **6.23** | 34.86 |
| UniGMR | **81.51** | **30.98** | 6.73 | **35.93** |

<p align="center">
  <img src="../assets/fig3_diagnostics.png" width="780" alt="Full-Decodable diagnostics for active-slot hits and event-presence calibration">
</p>

[Table II](tables/table2_geq_ablation.tex) · [Macro and Verbose results](table2_macro_aligned.csv) · [Validation fusion weights](fusion/validation_coefficients.csv) · [Fusion CV audit](appendix_fusion_audit.csv) · [Figure 4](../assets/fig4_threshold_curves.pdf) · [Figure 5](../assets/fig5_threshold_curves.pdf) · [Threshold data](threshold_curves/threshold_curves.csv)

## 4. Query rewrites

Across five backbones and four query styles, UniGMR improves mAP and mR+@5 in 19 of 20 combinations and AUROC in 15 of 20. On Verbose queries, DMMA alone reaches 64.75 AUROC and 14.41 Raw ECE. UniGMR reaches 68.33 AUROC, 8.44 Raw ECE and 32.33 calibrated G-mIoU@1 AUC. [Query-style table](tables/table5_query_style.tex) · [Scores and differences](table11_query_style.csv) · [Verbose calibration](table2_macro_aligned.csv)

## 5. FlashVTG transfer and video MLLMs

| Split | FlashVTG-GMR method | mAP ↑ | AUROC ↑ | Raw ECE ↓ |
| --- | --- | ---: | ---: | ---: |
| Standard | Baseline | 26.29 | 76.49 | 13.74 |
| Standard | + UniGMR Stage 2 | 26.29 | 76.77 | 4.86 |
| Full-Decodable | Baseline | 21.85 | 82.39 | 11.81 |
| Full-Decodable | + UniGMR Stage 2 | 21.85 | 82.54 | 6.08 |

| Full-Decodable model | mAP ↑ | AUROC ↑ |
| --- | ---: | ---: |
| VideoJev-4B | 2.58 | 63.35 |
| Video-ORA-4B | 1.62 | 61.86 |
| TimeLens2-4B | 2.37 | 58.41 |
| BAM-DETR + UniGMR | 22.17 | 83.75 |

The video MLLM rows use frame-level inference. The replay scores the saved predictions. DETR and FlashVTG use pre-extracted features with supervised Stage-1 training. On the paper's RTX 3090 timing protocol, FlashVTG averages 21.56 ms per query and FlashVTG + Stage 2 averages 23.88 ms. The timing commands measure the current host.

[Contextual comparison](tables/table5_mllm_compact.tex) · [FlashVTG appendix](tables/table_supp_flashvtg.tex) · [G-mIoU@3 results](flashvtg/gmiou3_results.csv) · [Video MLLM archive results](video_mllm.csv) · [DETR timing](unigmr_aligned_latency.csv) · [FlashVTG timing](flashvtg/latency.json)

## 6. Reproduction verification and provenance

- Installed the pinned Python 3.10 and CUDA 12.4 environment offline using the local wheelhouse. [Environment guide](../environment/README.md)
- Verified 92 paper checkpoints, all pre-extracted feature hashes and eight label splits. [Checkpoint manifest](checkpoints.csv) · [Split manifest](data_splits.csv)
- Recomputed 3,232 threshold records with the exact archived values and replayed 232 checked FlashVTG metrics at two-decimal precision. [Figure points](threshold_curves/threshold_curves.csv) · [FlashVTG prediction manifest](flashvtg/prediction_sha256.json)
- Ran one full Standard training epoch for Moment-DETR DMMA and one epoch for its frozen GEQ, then fitted fusion on validation and evaluated the newly generated checkpoints on Standard. Verified interruption and resumption across two complete Stage-1 Baseline epochs.
- Ran a raw-video feature extraction pilot covering CLIP video, SlowFast video, CLIP text, array hashes and encoder-state validation. Raw Full test labels filtered to the exact 2,970-query paper split by SHA-256. The archived arrays remain the inputs for exact paper replay. [Feature guide](../docs/features.md)
- Fresh FlashVTG inference gave 24.97 mAP on noun-phrase queries in the PyTorch 2.6 environment. The archived predictions reproduced 24.99. [Reproduction notes](../docs/reproduction.md)
- Validation AUROC determined GEQ selection and the validation split determined fusion. Test localization influenced the choice of six historically continued DMMA checkpoints. [Recorded training budgets and selection](training_budgets.csv)
