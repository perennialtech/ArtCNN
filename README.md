# ArtCNN

**Pareto-efficient 2× and native 4× upscaling of clean still images in the browser.**

ArtCNN runs zero-dependency WebGPU compute shaders with an automatic WebGL 2 GPU backend (MRT + `std140` UBO weights + `RGBA16F` feature arrays + PBO strip readback, working both on the main thread and inside `OffscreenCanvas` Web Workers) and a `Float32Array` CPU fallback directly on 3-channel RGB images. Models are trained strictly on clean multi-kernel downscales (`AREA`, `BICUBIC`, `BILINEAR`, `LANCZOS-3`) of lossless original PNG anime illustrations so clean lineart, cel fills, and digital illustrations upscale without restoration blur or codec assumptions.

## Browser Pareto frontier

### 2× clean-still upscaling

Evaluated on the sealed 121-image v2 artist-disjoint lossless PNG holdout (`training/manifests/holdout-manifest.json`, 120 artist clusters) and confirmed on the 210-image v3 artist-disjoint holdout (`training/manifests/holdout-v3-manifest.json`, 210 artist clusters, 70 per style bucket) across clean 2× `area`, `bicubic`, and `lanczos4` downscales (`training/pareto_results_2x.json`, `training/pareto_results_2x_v3.json`). GPU latency is median wall-clock time on a 1024×1024 image (`f16`) measured via `node Web/tests/bench_webgpu.mjs` (`tileSize=256`) and `node Web/tests/bench_webgl.mjs` (`tileSize=512`) on AMD RDNA-2 Chromium:

| Model | Skip | FP16 size | MACs / px | 1024² WebGPU | 1024² WebGL 2 | v2 PSNR | v2 SSIM | v2 LPIPS | v2 DISTS | v3 PSNR | v3 DISTS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bilinear | — | — | — | — | — | 31.273 dB | 0.94392 | 0.10578 | 0.10984 | 31.491 dB | 0.10830 |
| Bicubic | — | — | — | — | — | 32.520 dB | 0.95292 | 0.08984 | 0.08813 | 32.746 dB | 0.08628 |
| Lanczos4 | — | — | — | — | — | 32.522 dB | 0.94911 | 0.09712 | 0.08527 | 32.754 dB | 0.08329 |
| [C3F8 Clean](Web/models/ArtCNN_C3F8_Clean.json) | Catmull-Rom | 6.7 KB | 3,384 | 8.5 ms | 8.0 ms | 35.085 dB | 0.96445 | 0.03034 | 0.03764 | 35.169 dB | 0.03670 |
| [C4F32 Clean](Web/models/ArtCNN_C4F32_Clean.json) | Bilinear | 98.8 KB | 50,400 | 9.3 ms | 12.2 ms | 36.332 dB | 0.96915 | 0.02369 | 0.02884 | 36.276 dB | 0.02851 |
| [R6F48 Clean](Web/models/ArtCNN_R6F48_Clean.json) | Bilinear | 540.5 KB | 276,048 | 22.7 ms | 39.4 ms | 37.198 dB | 0.97162 | 0.01872 | 0.02215 | 37.059 dB | 0.02208 |

Paired cluster-bootstrap gains over the previous v2 clean-still checkpoints (all two-sided `p <= 0.004`, 120 artist clusters on v2 / 210 on v3):

- **C3F8 Clean**: `+1.152 dB` PSNR (95% CI `[+1.090, +1.222]`), `-0.00801` LPIPS, `-0.00364` DISTS on v2 (`+1.098 dB` PSNR, `-0.00354` DISTS on v3).
- **C4F32 Clean**: `+1.619 dB` PSNR (95% CI `[+1.503, +1.738]`), `-0.01099` LPIPS, `-0.00375` DISTS on v2 (`+1.492 dB` PSNR, `-0.00372` DISTS on v3).
- **R6F48 Clean**: `+1.959 dB` PSNR (95% CI `[+1.835, +2.098]`), `-0.01299` LPIPS, `-0.00569` DISTS on v2 (`+1.809 dB` PSNR, `-0.00580` DISTS on v3).

### Native 4× clean-still upscaling

Evaluated on the same v2 (121-image) and v3 (210-image) sealed holdouts across clean 4× `area`, `bicubic`, and `lanczos4` downscales (`training/pareto_results_4x.json`, `training/pareto_results_4x_v3.json`), compared against chaining 2× models twice (`2×→2×`):

| Model | Skip | FP16 size | MACs / px | 1024² WebGPU | 1024² WebGL 2 | v2 PSNR | v2 SSIM | v2 LPIPS | v2 DISTS | v3 PSNR | v3 DISTS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bilinear | — | — | — | — | — | 26.422 dB | 0.86720 | 0.29690 | 0.22325 | 26.609 dB | 0.22129 |
| Bicubic | — | — | — | — | — | 26.544 dB | 0.86754 | 0.30265 | 0.21894 | 26.734 dB | 0.21674 |
| Lanczos4 | — | — | — | — | — | 26.414 dB | 0.85644 | 0.30905 | 0.22235 | 26.604 dB | 0.22006 |
| C3F8 Clean (chained 2×→2×) | Catmull-Rom | 6.7 KB | 16,920 | — | — | 27.600 dB | 0.88866 | 0.15602 | 0.16119 | 27.712 dB | 0.15859 |
| [C3F8 Clean 4x](Web/models/ArtCNN_C3F8_Clean_4x.json) | Catmull-Rom | 11.8 KB | 5,976 | 15.7 ms | 20.4 ms | 27.778 dB | 0.89075 | 0.14850 | 0.15395 | 27.898 dB | 0.15152 |
| C4F32 Clean (chained 2×→2×) | Bilinear | 98.8 KB | 252,000 | — | — | 28.252 dB | 0.89945 | 0.12712 | 0.13513 | 28.317 dB | 0.13345 |
| R6F48 Clean (chained 2×→2×) | Bilinear | 540.5 KB | 1,380,240 | — | — | 28.508 dB | 0.90367 | 0.11996 | 0.12620 | 28.551 dB | 0.12404 |
| [C4F32 Clean 4x](Web/models/ArtCNN_C4F32_Clean_4x.json) | Bilinear | 119.2 KB | 60,768 | 17.3 ms | 23.3 ms | 28.931 dB | 0.90705 | 0.10627 | 0.10342 | 28.969 dB | 0.10354 |

Native single-pass 4× strictly dominates chained 2×→2× on both quality and compute (`p = 0.0005` on all metrics): **C3F8 Clean 4x** uses 2.8× fewer MACs than chained C3F8 while gaining `+0.178 dB` PSNR (95% CI `[+0.146, +0.207]`) and `-0.00724` DISTS on v2 (`+0.186 dB` on v3), and **C4F32 Clean 4x** uses 4.1× fewer MACs than chained C4F32 while gaining `+0.680 dB` PSNR (95% CI `[+0.603, +0.760]`) and `-0.03171` DISTS on v2 (`+0.651 dB` on v3), also outperforming chained R6F48 at 22.7× lower compute.

Every shipped tier (`C3F8 Clean`, `C4F32 Clean`, `R6F48 Clean`, `C3F8 Clean 4x`, `C4F32 Clean 4x`) is strictly non-dominated across compute, weight size, PSNR, SSIM, LPIPS, and DISTS.

## Browser demo & JavaScript API

Try the [live WebGPU demo](https://perennialtech.github.io/ArtCNN/) or serve the repository root locally:

```sh
python3 -m http.server 8000
# Open http://localhost:8000/
```

Drop, open, or paste (`Ctrl+V`) any clean still image to compare Bilinear vs. ArtCNN at 2× or 4× with 100%/200% zoom and lossless PNG export.

```js
import { createWorkerUpscaler } from "./Web/src/index.js";

const upscaler = await createWorkerUpscaler({
  modelUrl: "./Web/models/ArtCNN_C4F32_Clean.json",
});

const outRgba = await upscaler.upscaleRgba(imageData.data, imageData.width, imageData.height, {
  scale: 2,        // 2 or 4 (or load ArtCNN_C4F32_Clean_4x.json for native 4x)
  tileSize: 256,
  onProgress: (p) => console.log(`${Math.round(p * 100)}%`),
});

upscaler.destroy();
```

See [Web/README.md](Web/README.md) for the full browser API and [training/README.md](training/README.md) for dataset building, skip-mode ablation, training, Pareto evaluation, and bundle export.

## Tests

```sh
node --test Web/tests/test_web.mjs
node Web/tests/bench_webgpu.mjs
node Web/tests/bench_webgl.mjs
PYTHONPATH=training uv run --frozen --group training python -m unittest discover -s training/tests -v
```

## Historical footnote

Earlier revisions of this repository (through commit [`a2560d0`](https://github.com/perennialtech/ArtCNN/tree/a2560d0), building on [Artoriuz/ArtCNN](https://github.com/Artoriuz/ArtCNN)) targeted real-time `mpv` GLSL video playback shaders, luma/chroma restoration models, and Python/ONNX CPU inference. Those assets and benchmarks remain preserved in Git history at [`a2560d0`](https://github.com/perennialtech/ArtCNN/tree/a2560d0).

ArtCNN is distributed under the [MIT license](LICENSE).
