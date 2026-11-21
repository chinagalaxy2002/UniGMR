<div align="center">

# UniGMR

**Unified Existence Decoupling and Query Decollapsing for Generalized Moment Retrieval**

Localize recurring events in video and reject queries whose events never occur.

[Method](#method) · [Soccer-GMR results](#soccer-gmr-results) · [Quick start](#quick-start) · [Reproduction notes](docs/reproduction.md)

<img src="assets/fig2_unigmr_framework.png" alt="UniGMR architecture showing pre-layer DMMA, a frozen localization backbone with GEQ, and calibrated local–global logit fusion" width="100%">

</div>

## Method

**Stage 1 · Decollapsing Multi-Moment Adapter (DMMA).** A shared adapter acts before each decoder layer to diversify query slots and improve coverage of recurring events. The Stage 1 model produces temporal proposals and a local event-presence score. [DMMA implementation](src/soccergmr/modules/interlayer_bind.py)

**Stage 2 · Global Event Query (GEQ).** Freeze the Stage 1 model and train a global query over the text and multi-layer video encoder features. Fit a non-negative fusion of the local and global presence logits on the validation set. The fusion operates on the same localization proposals. [GEQ implementation](src/soccergmr/geq.py) · [Fusion parameters](fusion/)

## Soccer-GMR results

Eight-backbone macro averages in percent. R85 uses a validation threshold targeting at least 85% positive recall. Full-Decodable is the decodable subset used in the benchmark evaluation.

| Split | Method | mAP ↑ | AUROC ↑ | R85 G-mIoU@1 ↑ | Cal. G-mIoU@1 AUC ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard | Baseline | 15.82 | 75.28 | 26.89 | 35.66 |
| | + DMMA | **18.64** | 76.27 | 29.97 | 37.18 |
| | **UniGMR** | **18.64** | **76.77** | **31.35** | **37.24** |
| Full-Decodable | Baseline | 14.22 | 80.17 | 26.08 | 34.04 |
| | + DMMA | **16.83** | 79.71 | 29.70 | 35.77 |
| | **UniGMR** | **16.83** | **81.51** | **30.98** | **35.93** |

DMMA improves multi-target mAP from **16.43 to 20.26** on Standard and **12.99 to 16.00** on Full-Decodable. UniGMR retains DMMA's localization mAP and improves R85 G-mIoU@1 by **4.46 / 4.90 percentage points** over Baseline. [Main results](results/tables/table1_main.tex) · [Multi-target results](results/tables/table3_multitarget.tex)

<details>
<summary>Backbones and additional results</summary>

Moment-DETR, QD-DETR, CG-DETR, Sim-DETR, EaTR, BM-DETR, BAM-DETR, and UVCOM.

- [DMMA component ablation](results/tables/table_supp_abc.tex) and [query-style robustness](results/tables/table5_query_style.tex)
- [High-recall and calibration results](results/table2_macro_aligned.csv) and [non-negative fusion results](results/fusion/test_macro.csv)
- [Video MLLM results](results/video_mllm.csv), [FlashVTG-GMR transfer](results/tables/table_supp_flashvtg.tex), and [matched DETR latency](results/unigmr_aligned_latency.csv)
- Calibrated threshold curves for all eight backbones. [Figure 4](assets/fig4_threshold_curves.pdf) · [Figure 5](assets/fig5_threshold_curves.pdf) · [Curve points](results/threshold_curves/threshold_curves.csv)

</details>

<p align="center">
  <img src="assets/fig3_diagnostics.png" alt="Full-Decodable performance diagnostics: active slot hit rates and event-presence reliability curves" width="86%">
</p>

## Quick start

Clone the repository and render the published summary with Python 3.10 or newer.

```bash
git clone https://github.com/chinagalaxy2002/UniGMR.git
cd UniGMR
./reproduce.sh report
```

Inference and training use a local asset directory with pre-extracted CLIP and SlowFast features, split labels, and checkpoint files. The paper asset bundle contains the exact inputs for these commands. [Input layout and commands](docs/reproduction.md) · [Checkpoint identifiers](results/checkpoints.csv) · [Training budgets](results/paper_method_training_budgets.csv)

```bash
python -m pip install -e .
export UNIGMR_ASSETS=/path/to/local-unigmr-assets

./reproduce.sh verify
./reproduce.sh infer --backbone moment_detr --method unigmr \
  --split test_standard test_full --device cuda:0
```

You can regenerate Figures 4 and 5 from the committed curve points after installing the plotting dependencies.

```bash
python -m pip install -e '.[report]'
./reproduce.sh threshold-curves
```

The reproduction guide covers FlashVTG Stage 2, the DMMA factorial ablation, validation-only calibration, and replaying archived predictions. [Reproduction guide](docs/reproduction.md)

Upstream backbone notices accompany the vendored source. [License](LICENSE)
