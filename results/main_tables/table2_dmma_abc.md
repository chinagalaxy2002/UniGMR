# Paper Table 2: Stage-1 DMMA Component Ablation on Soccer-GMR (8-Backbone Macro, %)

| RTR (L_bind) | DQR | GSD | Variant | Std mAP | Std Multi.AP | Full mAP | Full Multi.AP |
|:---:|:---:|:---:|---|---:|---:|---:|---:|
| -- | -- | -- | baseline | 13.69 | 14.37 | 12.21 | 11.19 |
| -- | yes | -- | abc-C | 12.55 | 12.17 | 11.27 | 9.54 |
| -- | -- | yes | abc-B | 10.12 | 9.85 | 9.20 | 7.74 |
| -- | yes | yes | abc-BC | 9.08 | 8.44 | 8.15 | 6.83 |
| yes | -- | -- | abc-A | 15.05 | 15.08 | 13.56 | 11.79 |
| yes | yes | -- | abc-AC | 15.02 | 14.54 | 14.15 | 12.73 |
| yes | -- | yes | abc-AB | 15.79 | 17.17 | 14.40 | 13.44 |
| yes | yes | yes | dmma | 17.70 | 19.46 | 16.40 | 15.18 |
