# Paper Table 2: Video MLLM and Efficiency Comparison on Soccer-GMR Standard (%)

| Group | Method | Params | Latency | AUROC ↑ | mAP ↑ | Source |
|---|---|---:|---:|---:|---:|---|
| General MLLM | TimeChat-7B | 7,000M | >800 ms | 50.85 | 0.49 | cited |
| General MLLM | TRACE-7B | 7,000M | >800 ms | 50.00 | 1.40 | cited |
| General MLLM | Qwen3-VL-4B (ZS) | 4,000M | >450 ms | 47.66 | 2.15 | cited |
| General MLLM | Qwen3-VL-4B (GRPO) | 4,000M | >450 ms | 53.21 | 2.91 | cited |
| 4B Specialist | VideoJev-4B | 4,000M | >7,500 ms | 64.18 | 1.98 | archived_shard_replay |
| 4B Specialist | Video-ORA-4B | 4,000M | >11,000 ms | 62.44 | 1.61 | archived_shard_replay |
| 4B Specialist | TimeLens2-4B | 4,000M | >14,000 ms | 58.79 | 1.79 | archived_shard_replay |
| Non-DETR Pyramid | FlashVTG-GMR | 10.60M | 25.2 ms | 76.49 | 26.29 | live_checkpoint_eval |
| Non-DETR Pyramid | FlashVTG-GMR+Stage-2 | 12.71M | 29.4 ms | 76.77 | 26.29 | live_checkpoint_eval |
| DETR + UniGMR | M-DETR+UniGMR | 7.46M | 16.3 ms | 75.90 | 13.35 | live_checkpoint_eval |
| DETR + UniGMR | CG+UniGMR | 15.78M | 34.9 ms | 77.51 | 18.76 | live_checkpoint_eval |
| DETR + UniGMR | Sim+UniGMR | 13.71M | 42.7 ms | 77.73 | 22.39 | live_checkpoint_eval |
| DETR + UniGMR | BAM+UniGMR | 17.66M | 89.3 ms | 77.99 | 23.76 | live_checkpoint_eval |
