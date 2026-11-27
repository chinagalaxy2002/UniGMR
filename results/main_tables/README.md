# Main-Paper Tables (Pages 1–6) Reproduction Summary

This directory contains the machine-verified reproductions of all five tables in pages 1–6 of `UniGMR_ICME2027.pdf` (excluding appendix tables), evaluated directly by live inference from the archived checkpoints under `checkpoints/`.

## Verification Status

| Table | Paper Label | Scope | Cells Checked | Max Abs Diff | Status | Output Files |
| --- | --- | --- | ---: | ---: | :---: | --- |
| **Table 1** | `tab:main_8backbones` | Soccer-GMR 8 DETR backbones × 3 methods + Macro (Std & Full) | 270 | `0.0000` | PASS | [table1_main.md](table1_main.md), [table1_main.csv](table1_main.csv) |
| **Table 2** | `tab:dmma_abc_ablation` | Stage-1 DMMA $2^3$ component ablation (8-backbone macro) | 32 | `0.0000` | PASS | [table2_dmma_abc.md](table2_dmma_abc.md), [table2_dmma_abc.csv](table2_dmma_abc.csv) |
| **Table 3** | `tab:geq_operating_points` | Stage-2 GEQ, local–global fusion, and Joint FT ablation | 36 | `0.0100` | PASS | [table3_geq_ablation.md](table3_geq_ablation.md), [table3_geq_ablation.csv](table3_geq_ablation.csv) |
| **Table 4** | `tab:qvm2_main` | QV-M²-GMR across 17 video-disjoint ID/OOD splits (`R90 G@1`) | 30 | `0.0000` | PASS | [table4.md](table4.md), [table4_summary.csv](table4_summary.csv), [table4_per_split.csv](table4_per_split.csv) |
| **Table 5** | `tab:mllm_comparison` | Video MLLMs, FlashVTG-GMR (+Stage-2), and DETR+UniGMR | 18 | `0.0000` | PASS | [table5_mllm_efficiency.md](table5_mllm_efficiency.md), [table5_mllm_efficiency.csv](table5_mllm_efficiency.csv) |

*(Note: Table 3's single `0.01` rounding difference is `UniGMR (Joint FT)` Full `G@1` `29.95` vs `29.96` due to averaging full-precision floats vs. 2-decimal rounded per-backbone values. Live RTX 3090 single-query latencies in Table 5 fluctuate naturally within ~1–4 ms across runs while parameter counts match to the exact integer.)*

## Re-Running Verification

```bash
# Reproduce & verify all 5 main-paper tables from archived checkpoints:
./reproduce.sh main-tables --tables 1 2 3 4 5 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify --save-results

# Individual tables:
./reproduce.sh main-tables --tables 1 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify
./reproduce.sh main-tables --tables 2 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify
./reproduce.sh main-tables --tables 3 --devices cuda:0 cuda:1 --jobs-per-device 4 --verify
./reproduce.sh qvm2 table4 --devices cuda:0 cuda:1 --jobs-per-device 3 --verify
./reproduce.sh main-tables --tables 5 --devices cuda:0 --verify
```

## Archived Checkpoint Layout

- **Table 1**: `checkpoints/baseline_original/<bb>/`, `checkpoints/dmma_main/<bb>/best.pt`, `checkpoints/dmma_geq_auroc/<bb>/best_head.pt`, `fusion/<bb>.json`
- **Table 2**: `checkpoints/baseline_original/<bb>/`, `checkpoints/dmma_abc/{A,B,C,AB,AC,BC}/<bb>/best.pt` (`A=RTR`, `B=GSD`, `C=DQR`), `checkpoints/dmma_main/<bb>/best.pt`
- **Table 3**: `checkpoints/baseline_geq_auroc/<bb>/best_head.pt`, `checkpoints/dmma_geq_auroc/<bb>/best_head.pt`, `checkpoints/dmma_joint_ft/<bb>/best.pt`
- **Table 4**: `checkpoints/qvm2/{stage1,stage2}/{moment_detr,cg_detr,sim_detr}/{baseline,dmma}/best.pt` + `data/qvm2_gmr/`
- **Table 5**: `checkpoints/flashvtg/{baseline.ckpt,best_auroc.pt}`, `recorded/video_mllm/`, plus Table 1 UniGMR checkpoints for `{moment_detr,cg_detr,sim_detr,bam_detr}`
