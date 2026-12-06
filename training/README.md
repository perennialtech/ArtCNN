# Clean-still RGB training & Pareto export

This directory builds the clean-still dataset, runs skip-mode ablations, trains and evaluates the 2× and native 4× Pareto-optimal clean-still RGB models, and exports the browser bundles shipped in [`Web/models/`](../Web/models/).

## Shipped models & architecture families

- **C-series (`ArtCNNRGBConfig(family="c")`)**: 3-channel RGB input → `conv0` → `N` dense `3×3` layers with per-channel `PReLU` → `mix_global + conv0` → `features (F→3·scale²)` → `PixelShuffle(scale)` + RGB skip (`catmull_rom` or `bilinear`).
  - `ArtCNN_C3F8_Clean` (2×, `catmull_rom` skip, 3,384 MACs/px, 6.7 KB FP16)
  - `ArtCNN_C4F32_Clean` (2×, `bilinear` skip, 50,400 MACs/px, 98.8 KB FP16)
  - `ArtCNN_C3F8_Clean_4x` (native 4×, `catmull_rom` skip, 5,976 MACs/px, 11.8 KB FP16)
  - `ArtCNN_C4F32_Clean_4x` (native 4×, `bilinear` skip, 60,768 MACs/px, 119.2 KB FP16)
- **R-series (`ArtCNNRGBConfig(family="r")`)**: Residual blocks (`conv3×3 → PReLU → conv3×3 + residual`) between `conv0` and `mix_global`, giving higher clean-still fidelity at larger compute budgets.
  - `ArtCNN_R6F48_Clean` (2×, `bilinear` skip, 276,048 MACs/px, 540.5 KB FP16)

During training, internal `3×3` layers and `mix_global` use lossless 5-branch `FoldableECB` reparameterization (`--ecb`), cosine/EMA scheduling, and FP16 straight-through quantization-aware training (`--qat-frac 0.25`), with `channels_last` memory format, BF16 autocast (including BF16 VGG16 features in `DISTS`), fused AdamW, and `torch.compile`. Before export, `FoldableECB` collapses into a single standard `3×3` convolution with zero runtime overhead.

### Skip-mode ablation (`training/dev_skip_ablation.json`)

On the 150-image artist-disjoint v3 dev split (`training/manifests/val-v3-manifest.json`, 150 artist clusters), comparing `catmull_rom` vs. `bilinear` RGB skip under identical training budgets:

- **C3F8**: `catmull_rom` improved PSNR by `+0.148 dB` (95% CI `[+0.124, +0.175]`, `p = 0.0005`), SSIM by `+0.00128`, LPIPS by `-0.00134`, and DISTS by `-0.00264`. Promoted for `ArtCNN_C3F8_Clean` and `ArtCNN_C3F8_Clean_4x`.
- **C4F32**: `catmull_rom` regressed PSNR by `-0.033 dB` (95% CI `[-0.043, -0.023]`, `p = 0.0005`), SSIM by `-0.00051`, LPIPS by `+0.00046`, and DISTS by `+0.00078`. Kept `bilinear` for `ArtCNN_C4F32_Clean`, `ArtCNN_C4F32_Clean_4x`, and `ArtCNN_R6F48_Clean`.

## Training data & sealed splits

Models are trained on an artist-disjoint, style-stratified lossless PNG corpus curated from `deepghs/danbooru2024-sfw` (`training/build_danbooru_dataset.py`, `training/mint_powered_splits.py`, summary in `training/manifests/dataset_summary.json`, mirrored in `8q0sb/artcnn-clean-stills-v2` at commit `635f0ed56e3e5147e1b6eb38ebedb9923fbe6947`):

- **Train:** 5,643 verified-sharp lossless PNGs (3,940 unique artists: 2,400 standard digital illustrations, 1,443 flat/cel-shaded/official art, 1,800 painterly/scenic art; 71.9% Pixiv originals).
- **Dev validation:** 48-image v2 split (`val-manifest.json`, 46 artists) and 150-image balanced v3 split (`val-v3-manifest.json`, 150 artists: 50 per bucket) used for ablation and checkpoint selection.
- **Sealed holdouts:** 121-image v2 holdout (`holdout-manifest.json`, 120 artists: 50 standard, 21 cel/flat, 50 painterly/scenic) and 210-image balanced v3 holdout (`holdout-v3-manifest.json`, 210 artists: 70 per bucket), used strictly for final Pareto evaluation.

Every image passes pixel-level quality gates (rejecting real alpha transparency, grayscale/low chroma, 8×8 JPEG blockiness, and soft upscales, with oversized 4K+ canvases cleanly Lanczos-3 capped at 2048px) plus SHA-256 and perceptual dHash disjointness verification across all splits (minimum cross-split dHash Hamming distance 8). Training applies clean multi-kernel `2×` or `4×` downscales (`AREA`, `BICUBIC`, `BILINEAR`, and `LANCZOS-3`) with Charbonnier L1, Sobel edge, 2D FFT magnitude, SSIM, and periodic BF16 DISTS perceptual losses—without blur, codec compression, or temporal shimmer terms.

## Commands

Build the dataset and powered v3 splits:

```sh
python3 training/build_danbooru_dataset.py \
  --out-dir data --num-shards 240 --train-size 5643 --keep-manifests training/manifests --seed 42
python3 training/mint_powered_splits.py --data-dir data --out-dir training/manifests
```

Train a model on GPU:

```sh
PYTHONPATH=training python3 training/train_clean_stills.py \
  --train-manifest data/train-manifest.json --train-frames data/frames \
  --val-manifest training/manifests/val-v3-manifest.json --val-frames data/frames \
  --family c --filters 32 --blocks 4 --scale 2 --skip-mode bilinear --steps 14000 --ecb \
  --use-dists --dists-every 4 --compile \
  --output training/checkpoints/ArtCNN_C4F32_Clean.npz
```

Or run the full multi-phase training + sealed Pareto evaluation pipeline:

```sh
bash training/run_retrain_pipeline.sh . data training/checkpoints logs weights
```

Evaluate checkpoints on held-out clean stills (2× or 4×) with paired artist-cluster bootstrap CIs:

```sh
PYTHONPATH=training python3 training/eval_pareto.py \
  --ckpt-dir training/checkpoints --scale 2 \
  --holdout-manifest training/manifests/holdout-manifest.json --frames-dir data/frames \
  --output training/pareto_results_2x.json
```

Export browser bundles (`Web/models/*.json`, `*.bin`, `*.f16.bin`, and `catalog.json`):

```sh
PYTHONPATH=training uv run --frozen --group training python training/export_web.py
```

Run tests and WebGPU verification:

```sh
PYTHONPATH=training uv run --frozen --group training python -m unittest discover -s training/tests -v
node --test Web/tests/test_web.mjs
node Web/tests/bench_webgpu.mjs
```
