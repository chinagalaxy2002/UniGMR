# Soccer-GMR data and feature extraction

UniGMR trains on the paper's prepared Standard CLIP, SlowFast and text feature arrays. The Full-Decodable benchmark uses independently extracted Full features. The [asset manifest](../results/data_splits.csv) identifies the eight processed label files used in the paper. [Soccer-GMR annotations and data layout](https://github.com/dymm9977/generalized-moment-retrieval/tree/main/data) · [Upstream assets](https://huggingface.co/datasets/diiiA22B9S/Soccer-GMR)

## Raw inputs

Place the original three Full JSONLs and the raw videos you have obtained from the benchmark sources in the following layout. Videos from the benchmark's three source collections can be nested below the video directory. Their filename stems must be unique.

```text
inputs/
├── Full/{train,val,test}.jsonl
└── videos/
    ├── WC2022-GMR/
    ├── SportsMoments-GMR/
    └── SoccerReplay-GMR/
```

Each label row contains the integer `qid`, `vid`, query text and `relevant_windows`. An empty window list is a negative query. The original handoff records 5,042 videos and 22,119 queries. Its Full-Decodable exclusions remove 16 videos and 58 associated queries.

| Split | Original queries | Excluded | Retained | Positive | Negative |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 16,898 | 30 | 16,868 | 7,996 | 8,872 |
| Val | 2,235 | 12 | 2,223 | 1,123 | 1,100 |
| Test | 2,986 | 16 | 2,970 | 1,633 | 1,337 |

The released script filters the pinned video IDs before extraction. A new missing or unreadable input is reported by the script and can be corrected before rerunning the worker. [Exclusion list and historical split counts](../results/feature_extraction/full_decodable.json)

## Encoders and preprocessing

The local delivery directory includes CLIP ViT-B/32 and SlowFast 8×8 R50 weights in `.runtime/encoders/`. For a source-only checkout, supply the original weights with `--clip-weights` and `--slowfast-weights` to `features prepare` and provide FFmpeg and FFprobe on `PATH`. The extractor checks both weight hashes against the protocol. [Encoder sources and licenses](../code/feature_extraction/UPSTREAM.md) · [CLIP ViT-B/32 weights](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt) · [SlowFast 8×8 R50 weights](https://dl.fbaipublicfiles.com/pyslowfast/model_zoo/kinetics400/SLOWFAST_8x8_R50.pkl)

| Step | Paper configuration |
| --- | --- |
| Video sampling | 2-second clips, CLIP 0.5 fps, SlowFast 30 fps |
| Video preprocessing | Lighthouse loaders at 224 px, using container metadata when stream metadata is incomplete |
| CLIP video | `clip/<video_id>.npz` with `features` shaped `(T, 512)` |
| SlowFast video | `slowfast/<video_id>.npz` with `features` shaped `(T, 2304)` |
| Video alignment | Trim the two feature sequences to the shorter length |
| SlowFast normalization | 110 frozen BatchNorm3d layers use current-batch statistics. Batches contain up to 45 chronological clips from a single video |
| CLIP text | `clip_text/qid<id>.npz` with `last_hidden_state` shaped `(77, 512)` and `attention_mask` shaped `(77,)` |

## Prepare, extract and verify

```bash
./reproduce.sh features prepare --labels-dir inputs/Full --video-root inputs/videos \
  --shards 2 --output runs/features_full
./reproduce.sh features worker --shard 0 --device cuda:0 --output runs/features_full
./reproduce.sh features worker --shard 1 --device cuda:1 --output runs/features_full
./reproduce.sh features verify --output runs/features_full
```

`prepare` preserves the original labels and writes filtered copies and a manifest under the output directory. Use a separate output per extraction protocol or input set. Run workers concurrently on separate GPUs or in sequence. Each worker retries a failed file up to three times. Rerun the same worker after an interruption to reuse items whose manifest and hashes still match. The worker checks the frozen encoder state before and after its assigned items.

`verify` checks every output hash, both visual dimensions and sequence lengths, the text mask, and the filtered labels. It writes `.extraction/VERIFIED.json` after all shards complete. To run a pilot, use `--split test --limit-videos 1 --shards 1` at preparation and choose a separate output. To extract a style's text, use `--text-only --split test --labels-dir inputs/<style>`.

## Use the output

To test a regenerated Full feature bank on the paper split, use its feature root directly. `results/data_splits.csv` gives the expected SHA-256 for `runs/features_full/labels/test.jsonl`. The runner uses the already packaged, hash-matched test labels.

```bash
UNIGMR_FULL_FEATURES="$PWD/runs/features_full" ./reproduce.sh infer \
  --backbone moment_detr --method unigmr --split test_full --device cuda:0 \
  --output runs/regenerated_full_inference
```

For a separately prepared Standard visual and text bank, set `UNIGMR_STANDARD_FEATURES` to its feature root. The paper's results use the packaged upstream Standard arrays, including the Standard training set. The raw-video pilot in the pinned PyTorch 2.6 runtime matched the archived shapes and text mask. The largest absolute feature difference in that clip was 0.02393 in CLIP text. Use the verified packaged features for exact paper replay.

[Extraction script](../repro/features.py) · [Reproduction commands](../README.md#script-index)
