# SPDX-FileCopyrightText: 2026 perennialtech contributors
# SPDX-License-Identifier: MIT

"""Evaluate clean-still RGB models (2x or native 4x vs chained 2x->2x) on held-out frames and compute the Pareto frontier."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from models import ArtCNNRGB
from perceptual import AlexNetLPIPS, DISTS, find_dists_weights, find_lpips_weights, ssim_map


def _load_rgb(path: Path, scale: int = 2) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    return rgb[: h - (h % scale), : w - (w % scale)]


def _paired_bootstrap_ci(
    diffs: np.ndarray,
    clusters: Optional[List[str]] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI and two-sided sign-flip p-value clustered at the artist level."""
    if clusters is not None and len(clusters) == len(diffs):
        grouped: Dict[str, List[float]] = defaultdict(list)
        for c, d in zip(clusters, diffs):
            grouped[c].append(float(d))
        unit_diffs = np.array([float(np.mean(vs)) for vs in grouped.values()], dtype=np.float64)
    else:
        unit_diffs = np.asarray(diffs, dtype=np.float64)
    n = len(unit_diffs)
    mean = float(unit_diffs.mean()) if n > 0 else 0.0
    if n < 2:
        return {"mean_delta": mean, "ci95_lo": mean, "ci95_hi": mean, "p_value": 1.0, "n_clusters": int(n)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = unit_diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm_means = (signs * unit_diffs[None, :]).mean(axis=1)
    p_val = float((np.abs(perm_means) >= abs(mean)).mean())
    return {
        "mean_delta": round(mean, 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
        "p_value": round(max(p_val, 1.0 / n_boot), 5),
        "n_clusters": int(n),
    }


@torch.no_grad()
def eval_model(
    model: ArtCNNRGB | None,
    items: List[Tuple[np.ndarray, str]],
    device: torch.device,
    lpips_fn: AlexNetLPIPS | None,
    dists_fn: DISTS | None,
    scale: int = 2,
    classical_interp: int | None = None,
    chained_2x: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    kernels = [("area", cv2.INTER_AREA), ("bicubic", cv2.INTER_CUBIC), ("lanczos4", cv2.INTER_LANCZOS4)]
    per_k: Dict[str, Dict[str, List[float]]] = {k: {"psnr": [], "ssim": [], "lpips": [], "dists": []} for k, _ in kernels}
    per_img_psnr: List[float] = []
    per_img_ssim: List[float] = []
    per_img_lpips: List[float] = []
    per_img_dists: List[float] = []
    bucket_metrics: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"psnr": [], "ssim": [], "lpips": [], "dists": []})

    for hr, bucket in items:
        h, w, _ = hr.shape
        hr_t = torch.from_numpy(hr.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(device)
        img_p, img_s, img_l, img_d = [], [], [], []
        for k_name, interp in kernels:
            lr = cv2.resize(hr, (w // scale, h // scale), interpolation=interp)
            if model is not None:
                lr_t = torch.from_numpy(lr.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(device)
                if chained_2x:
                    # Realistic 8-bit uint8 rounding between 2x passes, matching Web/src/webgpu.js
                    mid = model(lr_t).clamp(0.0, 1.0)
                    mid = torch.round(mid * 255.0) / 255.0
                    pred = model(mid).clamp(0.0, 1.0)
                else:
                    pred = model(lr_t).clamp(0.0, 1.0)
            else:
                up = cv2.resize(lr, (w, h), interpolation=classical_interp or cv2.INTER_LINEAR)
                pred = torch.from_numpy(up.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(device)

            mse = float(F.mse_loss(pred, hr_t).item())
            psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
            ssim = float(ssim_map(pred, hr_t)[0].mean().item())
            per_k[k_name]["psnr"].append(psnr)
            per_k[k_name]["ssim"].append(ssim)
            img_p.append(psnr)
            img_s.append(ssim)
            if lpips_fn is not None:
                lp = float(lpips_fn(pred, hr_t).mean().item())
                per_k[k_name]["lpips"].append(lp)
                img_l.append(lp)
            if dists_fn is not None:
                ds = float(dists_fn(pred, hr_t).mean().item())
                per_k[k_name]["dists"].append(ds)
                img_d.append(ds)

        mp, ms = float(np.mean(img_p)), float(np.mean(img_s))
        per_img_psnr.append(mp)
        per_img_ssim.append(ms)
        bucket_metrics[bucket]["psnr"].append(mp)
        bucket_metrics[bucket]["ssim"].append(ms)
        if img_l:
            ml = float(np.mean(img_l))
            per_img_lpips.append(ml)
            bucket_metrics[bucket]["lpips"].append(ml)
        if img_d:
            md = float(np.mean(img_d))
            per_img_dists.append(md)
            bucket_metrics[bucket]["dists"].append(md)

    out: Dict[str, Any] = {}
    for k_name in per_k:
        out[f"{k_name}_psnr"] = float(np.mean(per_k[k_name]["psnr"]))
        out[f"{k_name}_ssim"] = float(np.mean(per_k[k_name]["ssim"]))
        if per_k[k_name]["lpips"]:
            out[f"{k_name}_lpips"] = float(np.mean(per_k[k_name]["lpips"]))
        if per_k[k_name]["dists"]:
            out[f"{k_name}_dists"] = float(np.mean(per_k[k_name]["dists"]))
    out["mean_psnr"] = float(np.mean([out[f"{k}_psnr"] for k, _ in kernels]))
    out["mean_ssim"] = float(np.mean([out[f"{k}_ssim"] for k, _ in kernels]))
    if lpips_fn is not None:
        out["mean_lpips"] = float(np.mean([out[f"{k}_lpips"] for k, _ in kernels]))
    if dists_fn is not None:
        out["mean_dists"] = float(np.mean([out[f"{k}_dists"] for k, _ in kernels]))

    if len(bucket_metrics) > 1 or "default" not in bucket_metrics:
        out["per_bucket"] = {
            b: {
                "count": len(v["psnr"]),
                "psnr": round(float(np.mean(v["psnr"])), 3),
                "ssim": round(float(np.mean(v["ssim"])), 5),
                **({"lpips": round(float(np.mean(v["lpips"])), 5)} if v["lpips"] else {}),
                **({"dists": round(float(np.mean(v["dists"])), 5)} if v["dists"] else {}),
            }
            for b, v in sorted(bucket_metrics.items())
        }

    per_img = {
        "psnr": np.array(per_img_psnr, dtype=np.float64),
        "ssim": np.array(per_img_ssim, dtype=np.float64),
        **({"lpips": np.array(per_img_lpips, dtype=np.float64)} if per_img_lpips else {}),
        **({"dists": np.array(per_img_dists, dtype=np.float64)} if per_img_dists else {}),
    }
    return out, per_img


def _model_macs_per_lr_px(model: ArtCNNRGB) -> int:
    return int(sum(mod.in_channels * mod.out_channels * 9 for mod in model.modules() if isinstance(mod, torch.nn.Conv2d)))


def _base_model_key(stem: str) -> str:
    return stem[:-3] if stem.endswith("_4x") else stem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=int, choices=[2, 4], default=2)
    parser.add_argument("--baseline-dir", type=Path, default=None, help="Optional baseline checkpoint dir for paired CI deltas")
    parser.add_argument("--chained-2x-dir", type=Path, default=None, help="When --scale 4, evaluate chained 2x->2x models here and compute paired CIs")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    entries = json.loads(args.holdout_manifest.read_text(encoding="utf-8"))
    kept_entries = [e for e in entries if (args.frames_dir / e["file"]).exists()]
    items: List[Tuple[np.ndarray, str]] = [
        (_load_rgb(args.frames_dir / e["file"], scale=args.scale), str(e.get("bucket", "default")))
        for e in kept_entries
    ]
    clusters: List[str] = [str(e.get("artist") or e["file"]) for e in kept_entries]
    print(f"Evaluating ({args.scale}x) on {len(items)} held-out clean RGB frames...", flush=True)

    lpips_w = find_lpips_weights()
    lpips_fn = AlexNetLPIPS(*lpips_w).to(device).eval() if lpips_w else None
    dists_w = find_dists_weights()
    dists_fn = DISTS(*dists_w).to(device).eval() if dists_w else None
    print(f"Perceptual metrics: LPIPS={'ON' if lpips_fn else 'OFF'}, DISTS={'ON' if dists_fn else 'OFF'}", flush=True)

    results = []
    for name, interp in [("Bilinear", cv2.INTER_LINEAR), ("Bicubic", cv2.INTER_CUBIC), ("Lanczos4", cv2.INTER_LANCZOS4)]:
        m, _ = eval_model(None, items, device, lpips_fn, dists_fn, scale=args.scale, classical_interp=interp)
        m["id"] = name
        m["params"] = 0
        m["macs_per_px"] = 0
        results.append(m)

    new_per_img: Dict[str, Dict[str, np.ndarray]] = {}
    for ckpt in sorted(args.ckpt_dir.glob("*.npz")):
        if ckpt.name.endswith(".stage2_raw.npz"):
            continue
        model = ArtCNNRGB.from_npz(ckpt).to(device).eval()
        if model.config.scale != args.scale:
            print(f"  Skipping {ckpt.name} (scale={model.config.scale}x != requested {args.scale}x)", flush=True)
            continue
        m, per_img = eval_model(model, items, device, lpips_fn, dists_fn, scale=args.scale)
        params = sum(p.numel() for p in model.parameters())
        macs = _model_macs_per_lr_px(model)
        m["id"] = ckpt.stem
        m["arch"] = model.config.arch_name()
        m["scale"] = int(model.config.scale)
        if hasattr(model.config, "skip_mode"):
            m["skip_mode"] = str(model.config.skip_mode)
        m["params"] = int(params)
        m["macs_per_px"] = int(macs)
        results.append(m)
        new_per_img[ckpt.stem] = per_img
        lp_s = f" LPIPS={m['mean_lpips']:.5f}" if "mean_lpips" in m else ""
        ds_s = f" DISTS={m['mean_dists']:.5f}" if "mean_dists" in m else ""
        print(f"  {ckpt.stem}: params={params:,} macs/px={macs:,} PSNR={m['mean_psnr']:.3f} SSIM={m['mean_ssim']:.5f}{lp_s}{ds_s}", flush=True)

    neural = [r for r in results if r["macs_per_px"] > 0]
    for r in neural:
        dominated = any(
            (other["macs_per_px"] <= r["macs_per_px"] and other["mean_psnr"] >= r["mean_psnr"])
            and (other["macs_per_px"] < r["macs_per_px"] or other["mean_psnr"] > r["mean_psnr"])
            for other in neural
        )
        r["pareto_optimal"] = not dominated

    payload: Dict[str, Any] = {"scale": args.scale, "frames": len(items), "models": results}

    if args.baseline_dir is not None and args.baseline_dir.is_dir():
        print(f"\nEvaluating baseline checkpoints in {args.baseline_dir} for paired comparisons...", flush=True)
        baselines: Dict[str, Any] = {}
        paired: Dict[str, Any] = {}
        for bckpt in sorted(args.baseline_dir.glob("*.npz")):
            if bckpt.name.endswith(".stage2_raw.npz"):
                continue
            model = ArtCNNRGB.from_npz(bckpt).to(device).eval()
            if model.config.scale != args.scale:
                continue
            bm, b_per_img = eval_model(model, items, device, lpips_fn, dists_fn, scale=args.scale)
            baselines[bckpt.stem] = bm
            if bckpt.stem in new_per_img:
                n_per_img = new_per_img[bckpt.stem]
                paired[bckpt.stem] = {
                    metric: _paired_bootstrap_ci(n_per_img[metric] - b_per_img[metric], clusters=clusters)
                    for metric in n_per_img
                    if metric in b_per_img
                }
                dp = paired[bckpt.stem]["psnr"]
                print(
                    f"  delta {bckpt.stem}: PSNR {dp['mean_delta']:+.3f} dB "
                    f"(95% CI [{dp['ci95_lo']:+.3f}, {dp['ci95_hi']:+.3f}], p={dp['p_value']:.4f})",
                    flush=True,
                )
        payload["baseline_models"] = baselines
        payload["paired_vs_baseline"] = paired

    if args.scale == 4 and args.chained_2x_dir is not None and args.chained_2x_dir.is_dir():
        print(f"\nEvaluating chained 2x->2x checkpoints in {args.chained_2x_dir} (with uint8 rounding between passes)...", flush=True)
        chained_models: Dict[str, Any] = {}
        chained_per_img: Dict[str, Dict[str, np.ndarray]] = {}
        for cckpt in sorted(args.chained_2x_dir.glob("*.npz")):
            if cckpt.name.endswith(".stage2_raw.npz"):
                continue
            model = ArtCNNRGB.from_npz(cckpt).to(device).eval()
            if model.config.scale != 2:
                continue
            cm, c_per_img = eval_model(model, items, device, lpips_fn, dists_fn, scale=4, chained_2x=True)
            params = sum(p.numel() for p in model.parameters())
            # Pass 1 runs at 1x LR (1 * macs_2x), Pass 2 runs at 2x LR (4 * macs_2x) => 5 * macs_2x per LR pixel
            macs_chained = 5 * _model_macs_per_lr_px(model)
            cm["id"] = f"{cckpt.stem}_chained2x"
            cm["arch"] = model.config.arch_name()
            cm["params"] = int(params)
            cm["macs_per_px"] = int(macs_chained)
            chained_models[cckpt.stem] = cm
            chained_per_img[cckpt.stem] = c_per_img
            lp_s = f" LPIPS={cm['mean_lpips']:.5f}" if "mean_lpips" in cm else ""
            ds_s = f" DISTS={cm['mean_dists']:.5f}" if "mean_dists" in cm else ""
            print(
                f"  [chained 2x->2x] {cckpt.stem}: params={params:,} macs/px={macs_chained:,} "
                f"PSNR={cm['mean_psnr']:.3f} SSIM={cm['mean_ssim']:.5f}{lp_s}{ds_s}",
                flush=True,
            )

        paired_4x: Dict[str, Any] = {}
        for native_stem, n_per_img in new_per_img.items():
            base_key = _base_model_key(native_stem)
            match_key = native_stem if native_stem in chained_per_img else (base_key if base_key in chained_per_img else None)
            if match_key is None:
                continue
            c_per_img = chained_per_img[match_key]
            paired_4x[f"{native_stem}_vs_{match_key}_chained2x"] = {
                metric: _paired_bootstrap_ci(n_per_img[metric] - c_per_img[metric], clusters=clusters)
                for metric in n_per_img
                if metric in c_per_img
            }
            dp = paired_4x[f"{native_stem}_vs_{match_key}_chained2x"]["psnr"]
            print(
                f"  paired ({native_stem} - {match_key} chained 2x->2x): PSNR {dp['mean_delta']:+.3f} dB "
                f"(95% CI [{dp['ci95_lo']:+.3f}, {dp['ci95_hi']:+.3f}], p={dp['p_value']:.4f})",
                flush=True,
            )
        payload["chained_2x_models"] = chained_models
        payload["paired_native_4x_vs_chained_2x"] = paired_4x

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
