# Error analysis

What limits the two trained models, measured on the **validation split only** (988 images, 116
devices). The test split was not touched, so it stays valid for final numbers. Every figure comes from
[errors.json](results/analysis/errors.json), [robustness.json](results/analysis/robustness.json) or
[profile.json](results/analysis/profile.json), and can be explored on the app's Error analysis page.

```powershell
python -m roadvision analyze-errors   # about 10 minutes on the RTX 5060
python -m roadvision robustness
python -m roadvision profile          # only while nothing else uses the GPU
```

## Lane markings: mostly a resolution problem

Validation IoU is 0.536 (SegFormer-B0) and 0.537 (DeepLabV3+), far below every other class.

| Evidence | SegFormer-B0 | DeepLabV3+ |
|---|---|---|
| Markings up to 4 px wide that are found (5,370 of 9,427 markings) | 3% | 4% |
| Markings 16 to 32 px wide that are found | 89% | 87% |
| Missed marking pixels that are predicted as road | 94% | 95% |
| Predicted marking area compared with the true area | 78% | 81% |
| Lane precision, exact pixel → within 8 px | 0.795 → 0.965 | 0.779 → 0.960 |
| Lane recall, exact pixel → within 8 px | 0.622 → 0.828 | 0.633 → 0.839 |

"Found" means at least half of the marking's pixels are predicted correctly.

- **The output grid is too coarse.** Both models predict on a 128x96 grid. Shrinking the *true labels* to
  that grid and enlarging them again, with no model involved, already lowers lane IoU to **0.586**. On the
  512x384 input grid it would be 0.935. This is a reference point, not a hard limit: a model's soft scores
  can place an edge between grid cells.
- **Whole markings are missed, not just edges.** With an 8 px tolerance almost every predicted marking is
  right, but about one in six true marking pixels still has no prediction nearby.
- **Rarity alone does not explain it.** `movable` covers only 2.9% of pixels and reaches 0.82. Lane
  markings are both rare (0.6%) *and* thin.

### A larger input helps without retraining

| Input | SegFormer-B0 lane IoU / mIoU | DeepLabV3+ lane IoU / mIoU |
|---|---|---|
| 384x288 | 0.475 / 0.820 | 0.476 / 0.817 |
| 512x384 (as trained) | 0.536 / 0.842 | 0.537 / 0.842 |
| 768x576 | **0.590 / 0.856** | **0.586 / 0.852** |
| 1024x768 | 0.602 / 0.843 | 0.586 / 0.833 |

At 768x576 the paired gain in lane IoU is +0.054 (95% interval +0.050 to +0.057) for SegFormer-B0 and
+0.049 (+0.044 to +0.054) for DeepLabV3+. It costs about 1 ms per frame on the GPU. At 1024x768 objects
no longer have the size seen in training and the other classes get worse. The default stays 512x384,
because the published numbers use it and this choice has not been checked on the test split. The app
offers it as "Input size".

## Other findings

- **Errors sit at edges.** Pixels within 4 px of a class edge are 5% of the image and hold 54% of
  SegFormer-B0's errors. The error rate falls from 34% at the edge to 0.5% beyond 32 px.
- **Two thirds of the errors are shared.** 66% of each model's wrong pixels are also wrong for the other.
  This points at data and resolution more than at the architecture. Where the models differ, each is
  right about half the time.
- **Uncertainty finds most errors, but not missed markings.** Entropy separates wrong from right pixels with
  an AUROC of 0.956, but only 0.721 on true lane-marking pixels: missed markings are often confidently
  called road. Setting aside the 9% most uncertain pixels removes about 86% of all errors.

## Synthetic robustness

Six effects applied by software to 200 validation photos. They measure sensitivity to image
degradation, **not** performance in real rain, fog or darkness. mIoU at the strongest level:

| Effect | SegFormer-B0 | DeepLabV3+ | Difference (95% interval) |
|---|---|---|---|
| None | 0.840 | 0.839 | +0.001 (-0.004 to +0.005) |
| Motion blur, 31 px | 0.774 | 0.753 | +0.021 (+0.013 to +0.029) |
| Gaussian noise, sigma 50 | 0.770 | 0.736 | +0.033 (+0.023 to +0.045) |
| Brightness x0.1 | 0.756 | 0.696 | +0.059 (+0.047 to +0.072) |
| Overexposure x4 | 0.732 | 0.685 | +0.047 (+0.039 to +0.055) |
| JPEG quality 5 | 0.717 | 0.688 | +0.029 (+0.016 to +0.042) |
| Synthetic fog | 0.766 | 0.741 | +0.025 (+0.017 to +0.035) |

The models tie on clean images, but SegFormer-B0 loses less on all six effects at full strength. This is
one training run per model, so it is a lead worth checking with more seeds, not a verdict.

## Performance

Median of three alternating rounds in one session, so compare within this table, not with the README.

| GPU forward pass, one image | SegFormer-B0 | DeepLabV3+ |
|---|---|---|
| fp32 | 11.3 ms | 9.2 ms |
| fp16 | 14.4 ms | 11.8 ms |
| bf16 (used by the app) | 13.1 ms | 12.7 ms |
| Best throughput, bf16 | 335 images/s (batch 16) | 334 images/s (batch 8) |

| CPU forward pass, best thread count | SegFormer-B0 | DeepLabV3+ |
|---|---|---|
| PyTorch | 111 ms | 66.8 ms |
| PyTorch, channels-last | 131 ms | 56.6 ms |
| ONNX Runtime | 64.5 ms | 27.1 ms |

- **Lower precision is slower for a single image.** The time goes into launching many small GPU operations,
  and autocast adds casts on top. This is also why a larger input costs almost nothing.
- **ONNX Runtime is the best CPU option**: 1.7x and 2.5x faster than PyTorch here.
- **Cold start is seconds, not milliseconds**: about 10 s (SegFormer-B0) and 8 s (DeepLabV3+) from a new
  process to the first GPU prediction. The server keeps models loaded for this reason.

## Proposed training experiments

**Not run.** Each needs approval, about 30 minutes or more on the RTX 5060, and tuning on validation only.

| # | Change | Why | Success means |
|---|---|---|---|
| 1 | Train at 768x576 | Attacks the main cause; the same weights already gain 0.05 lane IoU | Lane IoU above 0.590 with mIoU at least 0.856 |
| 2 | Finer output grid (a 1/2-scale decoder stage) | Raises the limit set by the 128x96 grid | Lane IoU up at the same input size |
| 3 | Lane-weighted cross-entropy or Dice at 512x384 | Tests whether the 78% painted area is a loss problem | Painted area near 100% without losing precision |
| 4 | Three seeds per model | Needed before claiming any accuracy or robustness winner | Seed spread compared with the 0.002 gap |
| 5 | Stronger photometric augmentation | Low brightness and overexposure cost the most | Smaller loss on the same corruptions; clean mIoU unchanged |

Run 1 first: it has the strongest evidence. Change one thing at a time, or the cause of a gain is unknown.
