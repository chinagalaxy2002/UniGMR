# QV-M²-GMR data and features

QV-M²-GMR combines the QV-M² positive queries with in-domain absent query–clip pairs from Moment of Untruth. This reproduction protocol uses local dataset assets obtained from the original sources. The joined splits, features and trained weights are generated outside the source checkout or beneath an ignored `runs/` directory. [QV-M²](https://github.com/Zhuo-Cao/QV-M2) · [Moment of Untruth](https://github.com/keflanagan/MomentofUntruth)

## Input files

1. Obtain `train.jsonl`, `val.jsonl` and `test.jsonl` from the upstream QV-M² `data/QV-M2/` directory. Keep the original row order. [QV-M² positive annotations](https://github.com/Zhuo-Cao/QV-M2/tree/d5d40388a518a097e9bfd7d71bf69ab153501614/data/QV-M2)
2. Obtain the upstream `qvhl_id_neg_train.jsonl` and `qvhl_id_neg_val.jsonl` under `dataset/qvhighlights/indomain/`. Obtain the corresponding `outofdomain/` files for the optional rotation evaluation. The data builder accepts the Moment of Untruth checkout or its `dataset/qvhighlights/` directory. [Moment of Untruth labels](https://github.com/keflanagan/MomentofUntruth/tree/ac2adcdd56230a3169adf965fc7926d3ee2784ce/dataset/qvhighlights)
3. Download the released QVHighlights visual features. Extract them under a root that contains `vid_clip/` and `vid_slowfast/`, each containing one NPZ per clip ID. Keep the decimal suffixes in the filenames, such as `_60.0_210.0.npz`. [Feature download instructions](https://github.com/keflanagan/MomentofUntruth#features)
4. Obtain the CLIP ViT-B/32 weights. The extractor checks the SHA-256 and uses the included Lighthouse and OpenAI CLIP implementation. Install the [feature extraction dependencies](../environment/requirements-features.txt) in the same environment as UniGMR. [CLIP ViT-B/32 weights](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt) · [Encoder sources](../code/feature_extraction/UPSTREAM.md)

## Construct the fixed split

From the repository root, set these paths to your local inputs and output.

```bash
QV_WORK="$PWD/runs/qvm2_gmr"
QV_POS="/path/to/QV-M2/data/QV-M2"
MOU_ROOT="/path/to/MomentofUntruth"

./reproduce.sh qvm2 prepare --work-root "$QV_WORK" \
  --positive-labels "$QV_POS" --mou-root "$MOU_ROOT"
```

The script retains positive queries with at most ten windows, clamps the ends of the two annotated training intervals for queries 11267 and 11271 from 136 to 135 seconds, and encodes absent queries with empty windows and independent IDs. With seed 2026, it groups eligible in-domain validation negatives by QVHighlights clip ID and transfers whole clip groups into the test split until there are 320 negatives. Validation removes clips present in training or moved to test. The final fixed splits are disjoint in clip IDs. This isolation is defined on clip filenames.

| Split | Single-target | Multi-target | Absent | Total |
|---|---:|---:|---:|---:|
| Train | 5,454 | 3,363 | 7,218 | 16,035 |
| Validation | 844 | 535 | 1,201 | 2,580 |
| Test | 78 | 242 | 320 | 640 |

The script checks all three generated SHA-256 digests against the experiment before it writes anything. It refuses to overwrite different annotations already present at your chosen work root. Generated `data/annotations/SPLIT_AUDIT.json` records the counts and hashes.

## Prepare visual features and extract text

The QV protocol uses the upstream two-second QVHighlights CLIP and SlowFast arrays, stored as float16 and cast to float32 by the model loader. Visual arrays have channel dimensions 512 and 2304, respectively. The loader trims both sequences to the shorter length, which is 60–75 steps in the reference bank. Soccer-GMR Full-Decodable visual extraction follows its own [Lighthouse SlowFast BN45 protocol](features.md). For QV-M²-GMR, the releasable pipeline links the existing QVHighlights visual arrays and re-extracts text for each retained query using Lighthouse CLIP ViT-B/32. Text outputs record all 77 hidden states of dimension 512 and the 77-element attention mask, both in float32. Model configurations cap the consumed text at 32 tokens.

```bash
QV_BANK="/path/to/qvhighlights"
CLIP_WEIGHTS="/path/to/ViT-B-32.pt"

./reproduce.sh qvm2 features prepare --work-root "$QV_WORK" \
  --qv-features "$QV_BANK" --clip-weights "$CLIP_WEIGHTS"
./reproduce.sh qvm2 features worker --work-root "$QV_WORK" --device cuda:0
./reproduce.sh qvm2 features verify --work-root "$QV_WORK"
```

The default worker processes one query at a time, as in the historical GPU extractor. It accepts `--shards N --shard I` with zero-based shard indices. Launch one worker per shard with consistent shard counts, then run verification once all workers have finished. A rerun reuses completed arrays. Use `--reuse-text /path/to/verified/text-feature-root` at preparation to link already extracted embeddings by exact query text and matching CLIP weight hash. The worker can run on CPU when necessary. CPU and GPU CLIP arithmetic can differ, so for comparisons with archived results, prefer the archived verified features if they are available. All models in a comparison should consume the same feature bank.

Custom evaluation data can use `prepare --labels FILE --output FEATURE_ROOT` to create an independent bank. For an ID/OOD rotation union, reuse exact-text matches from the verified fixed feature bank, then extract new text on CPU in batches of 16 if desired. Supply the same `--output` path to `worker` and `verify`.

```text
runs/qvm2_gmr/
└── data/
    ├── annotations/
    │   ├── train.jsonl
    │   ├── val.jsonl
    │   ├── test.jsonl
    │   └── SPLIT_AUDIT.json
    └── features/
        ├── clip -> /path/to/qvhighlights/vid_clip
        ├── slowfast -> /path/to/qvhighlights/vid_slowfast
        ├── clip_text/qid<id>.npz
        └── .extraction/{MANIFEST,VERIFIED}.json
```

Verification checks all referenced video array dimensions and values, aligned temporal lengths, text dimensions and masks, and the label hashes. The linked upstream video files and all extraction artifacts remain on the local machine.
