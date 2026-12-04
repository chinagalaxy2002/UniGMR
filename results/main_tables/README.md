# Verified Main-Paper Tables (Final Sync)

All six main-paper tables of the UniGMR paper were reproduced by fresh live GPU inference from the 127 archived checkpoints under `checkpoints/` (**415 / 415 cells PASS**).

| Paper Table | File(s) | Verification |
| :--- | :--- | :--- |
| **Table 1** (`tab:main_8backbones`) | [table1_main.md](table1_main.md) · [CSV](table1_main.csv) | **PASS** (270/270, `max_diff=0.0000`) |
| **Table 2** (`tab:mllm_comparison`) | [table2_mllm_comparison.md](table2_mllm_comparison.md) · [CSV](table2_mllm_comparison.csv) | **PASS** (18/18, `max_diff=0.0000`) |
| **Table 3** (`tab:dmma_abc_ablation`) | [table3_dmma_abc.md](table3_dmma_abc.md) · [CSV](table3_dmma_abc.csv) · [Per-BB](table3_dmma_abc_per_backbone.csv) | **PASS** (36/36, `max_diff=0.0000`) |
| **Table 4** (`tab:geq_operating_points`) | [table4_geq_ablation.md](table4_geq_ablation.md) · [CSV](table4_geq_ablation.csv) | **PASS** (36/36, `max_diff=0.0100`) |
| **Table 5** (`tab:query_style_robustness`) | [table5_query_style_8bb.md](table5_query_style_8bb.md) · [CSV](table5_query_style_8bb.csv) | **PASS** (25/25, `max_diff=0.0100`) |
| **Table 6** (`tab:qvm2_main`) | [table6_qvm2.md](table6_qvm2.md) · [Summary CSV](table6_qvm2_summary.csv) · [17-Split CSV](table6_qvm2_per_split.csv) | **PASS** (30/30, `max_diff=0.0000`) |

Machine-readable verification logs:
- [soccergmr_tables_verification.json](soccergmr_tables_verification.json)
- [table2_verification.json](table2_verification.json)
- [table6_qvm2.json](table6_qvm2.json)
- Appendix verification: [../appendix_tables/appendix_verification.json](../appendix_tables/appendix_verification.json)
