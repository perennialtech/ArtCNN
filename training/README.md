# Clean-still RGB training & Pareto export

This directory builds the clean-still dataset, trains and evaluates the Pareto-optimal clean-still RGB models, and exports the browser bundles shipped in [`Web/models/`](../Web/models/).

## Architecture families

- **C-series (`ArtCNNRGBConfig(family="c")`)**: 3-channel RGB input → `conv0` → `N` dense `3×3` layers with per-channel `PReLU` → `mix_global + conv0` → `features (F→12)` → `PixelShuffle(2)` + `2×` bilinear RGB skip.
- **R-series (`ArtCNNRGBConfig(family="r")`)**: Residual blocks (`conv3×3 → PReLU → conv3×3 + residual`) between `conv0` and `mix_global`, giving higher clean-still fidelity at larger compute budgets.

During training, internal `3×3` layers use lossless 5-branch `FoldableECB` reparameterization (`--ecb`) and FP16 straight-through quantization-aware training (`--qat-frac 0.25`), with `channels_last` memory format, BF16 autocast (including BF16 VGG16 features in `DISTS`), fused AdamW, and `torch.compile`. Before export, `FoldableECB` collapses into a single standard `3×3` convolution with zero runtime overhead.

## Training data & clean downscales

Models are trained on an artist-disjoint, style-stratified lossless PNG corpus curated from `deepghs/danbooru2024-sfw` (`training/build_danbooru_dataset.py`, summary in `training/manifests/dataset_summary.json`):

- **Train:** 2,085 verified-sharp lossless PNGs (1,701 unique artists: 1,200 standard digital illustrations, 285 flat/cel-shaded/official art, 600 painterly/scenic art; 79.4% Pixiv originals).
- **Dev validation:** 48 artist-disjoint PNGs (46 unique artists) used for checkpoint selection.
- **Sealed holdout:** 121 artist-disjoint PNGs (120 unique artists: 50 standard, 21 cel/flat, 50 painterly/scenic) used strictly for final Pareto evaluation.

Every image passes pixel-level quality gates (rejecting real alpha transparency, grayscale/low chroma, 8×8 JPEG blockiness, and soft upscales, with oversized 4K+ canvases cleanly Lanczos-3 capped at 2048px) plus SHA-256 and perceptual dHash disjointness verification across splits. Training applies clean multi-kernel `2×` downscales (`AREA`, `BICUBIC`, `BILINEAR`, and `LANCZOS-3`) with Charbonnier L1, Sobel edge, 2D FFT magnitude, SSIM, and periodic BF16 DISTS perceptual losses—without blur, codec compression, or temporal shimmer terms.

## Commands

Build the dataset:

```sh
python3 training/build_danbooru_dataset.py \
  --out-dir data --num-shards 80 --train-size 2400 --val-size 60 --holdout-size 150 --seed 42
```

Train a model on GPU:

```sh
PYTHONPATH=training python3 training/train_clean_stills.py \
  --train-manifest data/train-manifest.json --train-frames data/frames \
  --val-manifest data/val-manifest.json --val-frames data/frames \
  --family c --filters 32 --blocks 4 --steps 14000 --ecb \
  --use-dists --dists-every 4 --compile \
  --output training/checkpoints/ArtCNN_C4F32_Clean.npz
```

Or run the full 4-model training + sealed Pareto evaluation pipeline:

```sh
bash training/run_retrain_pipeline.sh . data training/checkpoints logs weights
```

Evaluate all checkpoints on held-out clean stills and mark the Pareto frontier:

```sh
PYTHONPATH=training python3 training/eval_pareto.py \
  --ckpt-dir training/checkpoints \
  --holdout-manifest data/holdout-manifest.json --frames-dir data/frames \
  --output training/pareto_results.json
```

Export browser bundles (`Web/models/*.json`, `*.bin`, `*.f16.bin`, and `catalog.json`):

```sh
PYTHONPATH=training python3 training/export_web.py
```
