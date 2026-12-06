# SPDX-FileCopyrightText: 2026 perennialtech contributors
# SPDX-License-Identifier: MIT

"""Train Pareto-frontier clean-still RGB ArtCNN models for browser WebGPU inference.

Supports 2x and native 4x scaling, bilinear or Catmull-Rom skip connections,
exact GPU separable Lanczos-4 + OpenCV-aligned multi-kernel downscaling,
progressive patch scaling, frozen teacher distillation, decoupled two-stage
training (Stage 1 fidelity+KD -> Stage 2 DISTS+LPIPS+LDL+FP16 QAT), multi-metric
dev checkpoint selection, and built-in dev Pareto model soup.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from eval_pareto import _build_artist_clusters, _paired_bootstrap_ci
from models import ArtCNNRGB, ArtCNNRGBConfig
from perceptual import (
    AlexNetLPIPS,
    DISTS,
    FoldableECB,
    fft_magnitude_loss,
    find_dists_weights,
    find_lpips_weights,
    ldl_artifact_loss,
    sobel_edge_loss,
    ssim_loss,
    ssim_map,
)


def _load_rgb_frame(path: Path, scale: int = 2) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    return rgb[: h - (h % scale), : w - (w % scale)]


_LANCZOS4_KERNEL_CACHE: Dict[Tuple[torch.device, int], Tuple[torch.Tensor, int, int]] = {}


def _lanczos4_downsample(hr: torch.Tensor, scale: int = 2) -> torch.Tensor:
    """Exact GPU separable Lanczos-4 (a=4) downsampler matching cv2.INTER_LANCZOS4 for 2x and 4x."""
    dev = hr.device
    key = (dev, scale)
    if key not in _LANCZOS4_KERNEL_CACHE:
        a = 4
        center = 0.5 * (scale - 1)
        # Match cv2.INTER_LANCZOS4 exactly (8-tap a=4 kernel centered at (j+0.5)*scale - 0.5)
        k_min = math.floor(center) - (a - 1)
        k_max = math.floor(center) + a
        x = torch.arange(k_min, k_max + 1, dtype=torch.float32, device=dev) - center
        k = torch.where(
            x.abs() < 1e-6,
            torch.ones_like(x),
            torch.sin(math.pi * x) * torch.sin(math.pi * x / float(a)) / ((math.pi * x) ** 2 / float(a)),
        )
        k = torch.where(x.abs() >= float(a), torch.zeros_like(x), k)
        k = k / k.sum()
        pad_l = -k_min
        pad_r = k_max - (scale - 1)
        _LANCZOS4_KERNEL_CACHE[key] = (k, pad_l, pad_r)

    k, pad_l, pad_r = _LANCZOS4_KERNEL_CACHE[key]
    c = hr.shape[1]
    kh = k.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = k.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    x = F.pad(hr, (pad_l, pad_r, 0, 0), mode="replicate")
    x = F.conv2d(x, kh, stride=(1, scale), groups=c)
    x = F.pad(x, (0, 0, pad_l, pad_r), mode="replicate")
    x = F.conv2d(x, kv, stride=(scale, 1), groups=c)
    return x.clamp(0.0, 1.0)


def clean_downscale_batch(hr: torch.Tensor, mode: int, scale: int = 2) -> torch.Tensor:
    """Clean 2x or 4x downscale on GPU tensor (B, 3, H, W) in [0, 1]."""
    if mode == 0:
        return F.avg_pool2d(hr, kernel_size=scale, stride=scale)
    if mode == 1:
        return F.interpolate(
            hr, scale_factor=1.0 / scale, mode="bicubic", align_corners=False, antialias=True
        ).clamp(0.0, 1.0)
    if mode == 2:
        return F.interpolate(
            hr, scale_factor=1.0 / scale, mode="bilinear", align_corners=False, antialias=True
        ).clamp(0.0, 1.0)
    return _lanczos4_downsample(hr, scale=scale)


def _sample_patch_from_img(img: np.ndarray, ps: int, rng: np.random.Generator, scale: int = 2) -> torch.Tensor:
    h, w, _ = img.shape
    if h < ps or w < ps:
        new_w = max(w, ps)
        new_h = max(h, ps)
        new_w += (-new_w) % scale
        new_h += (-new_h) % scale
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        h, w, _ = img.shape
    best_crop = None
    best_score = -1.0
    trials = 2 if rng.random() < 0.7 else 1
    max_y = (h - ps) // scale
    max_x = (w - ps) // scale
    for _ in range(trials):
        y = int(rng.integers(0, max_y + 1)) * scale
        x = int(rng.integers(0, max_x + 1)) * scale
        crop = img[y : y + ps, x : x + ps]
        score = float(np.abs(np.diff(crop.astype(np.float32), axis=1)).mean())
        if score > best_score:
            best_score = score
            best_crop = crop
    assert best_crop is not None
    k = int(rng.integers(0, 4))
    if k:
        best_crop = np.rot90(best_crop, k)
    if rng.random() < 0.5:
        best_crop = np.fliplr(best_crop)
    arr = np.ascontiguousarray(best_crop.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)


class CleanPatchDataset(Dataset):
    """Edge-aware random HR RGB patch sampler from in-RAM clean stills."""

    def __init__(self, frames: List[np.ndarray], patch: int, steps: int, batch: int, seed: int, scale: int = 2):
        self.frames = frames
        self.patch = patch
        self.total = steps * batch
        self.seed = seed
        self.scale = scale
        weights = []
        for f in frames:
            sub = f[::8, ::8, 1].astype(np.int16)
            gx = np.abs(np.diff(sub, axis=1)).mean()
            gy = np.abs(np.diff(sub, axis=0)).mean()
            weights.append(float(gx + gy) + 1.0)
        p = np.array(weights, dtype=np.float64)
        self.probs = p / p.sum()

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, index: int) -> torch.Tensor:
        rng = np.random.default_rng(self.seed * 1_000_003 + index)
        idx = int(rng.choice(len(self.frames), p=self.probs))
        return _sample_patch_from_img(self.frames[idx], self.patch, rng, scale=self.scale)


class PatchBankDataset(Dataset):
    """Zero-PNG-decode memmap HR RGB patch sampler from a pre-extracted (N, P, P, 3) uint8 .npy bank."""

    def __init__(self, bank_path: Path, patch: int, steps: int, batch: int, seed: int, scale: int = 2):
        self.bank_path = str(bank_path)
        self.patch = patch
        self.total = steps * batch
        self.seed = seed
        self.scale = scale
        mm = np.load(self.bank_path, mmap_mode="r")
        self.num_crops, self.bank_h, self.bank_w, _ = mm.shape
        if self.bank_h < patch or self.bank_w < patch:
            raise ValueError(f"Patch bank shape {mm.shape} smaller than requested patch={patch}")
        self._mm = None

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, index: int) -> torch.Tensor:
        if self._mm is None:
            self._mm = np.load(self.bank_path, mmap_mode="r")
        rng = np.random.default_rng(self.seed * 1_000_003 + index)
        idx = int(rng.integers(0, self.num_crops))
        crop = self._mm[idx]
        if self.bank_h > self.patch or self.bank_w > self.patch:
            max_y = (self.bank_h - self.patch) // self.scale
            max_x = (self.bank_w - self.patch) // self.scale
            y = int(rng.integers(0, max_y + 1)) * self.scale
            x = int(rng.integers(0, max_x + 1)) * self.scale
            crop = crop[y : y + self.patch, x : x + self.patch]
        k = int(rng.integers(0, 4))
        if k:
            crop = np.rot90(crop, k)
        if rng.random() < 0.5:
            crop = np.fliplr(crop)
        arr = np.ascontiguousarray(crop.transpose(2, 0, 1), dtype=np.float32) / 255.0
        return torch.from_numpy(arr)


class LazyCleanPatchDataset(Dataset):
    """Disk-backed edge-aware HR RGB patch sampler with bounded per-worker LRU cache."""

    def __init__(
        self,
        paths: List[Path],
        weights: List[float],
        patch: int,
        steps: int,
        batch: int,
        seed: int,
        scale: int = 2,
        cache_size: int = 256,
    ):
        self.paths = paths
        self.patch = patch
        self.total = steps * batch
        self.seed = seed
        self.scale = scale
        self.cache_size = cache_size
        p = np.array(weights, dtype=np.float64)
        self.probs = p / p.sum()
        self._cache: Dict[int, np.ndarray] = {}
        self._order: List[int] = []

    def _get_img(self, idx: int) -> np.ndarray:
        img = self._cache.get(idx)
        if img is not None:
            return img
        img = _load_rgb_frame(self.paths[idx], scale=self.scale)
        if self.cache_size > 0:
            if len(self._order) >= self.cache_size:
                evict = self._order.pop(0)
                self._cache.pop(evict, None)
            self._cache[idx] = img
            self._order.append(idx)
        return img

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, index: int) -> torch.Tensor:
        rng = np.random.default_rng(self.seed * 1_000_003 + index)
        idx = int(rng.choice(len(self.paths), p=self.probs))
        return _sample_patch_from_img(self._get_img(idx), self.patch, rng, scale=self.scale)


def _make_config(family: str, filters: int, blocks: int, scale: int, skip_mode: str) -> ArtCNNRGBConfig:
    field_names = {f.name for f in dataclasses.fields(ArtCNNRGBConfig)}
    kwargs = dict(family=family, filters=filters, blocks=blocks, scale=scale)
    if "skip_mode" in field_names:
        kwargs["skip_mode"] = skip_mode
    elif skip_mode != "bilinear":
        raise ValueError(f"ArtCNNRGBConfig does not yet support skip_mode={skip_mode!r}; update training/models.py first.")
    return ArtCNNRGBConfig(**kwargs)


@torch.no_grad()
def init_model_from_npz(model: ArtCNNRGB, npz_path: Path) -> None:
    """Losslessly initialize an ArtCNNRGB model (including FoldableECB layers) from a folded .npz checkpoint."""

    def _load_block(block: torch.nn.Module, w_np: np.ndarray, b_np: np.ndarray) -> None:
        conv = block.conv
        if isinstance(conv, FoldableECB):
            dev = conv.conv3.weight.device
            dtype = conv.conv3.weight.dtype
            conv.initialize_from_conv(
                torch.from_numpy(w_np).to(device=dev, dtype=dtype),
                torch.from_numpy(b_np).to(device=dev, dtype=dtype),
            )
        else:
            dev = conv.weight.device
            dtype = conv.weight.dtype
            conv.weight.copy_(torch.from_numpy(w_np).to(device=dev, dtype=dtype))
            conv.bias.copy_(torch.from_numpy(b_np).to(device=dev, dtype=dtype))

    with np.load(npz_path) as data:
        _load_block(model.conv0, data["conv0.W"], data["conv0.b"])
        for i, layer in enumerate(model.internal):
            _load_block(layer, data[f"internal.{i}.W"], data[f"internal.{i}.b"])
        for i, p in enumerate(model.prelus):
            p.copy_(torch.from_numpy(data[f"prelu.{i}"]).to(device=p.device, dtype=p.dtype))
        _load_block(model.mix_global, data["mix_global.W"], data["mix_global.b"])
        _load_block(model.features, data["features.W"], data["features.b"])


def _pareto_score(metrics: Dict[str, float]) -> float:
    return float(
        metrics["psnr"]
        - 35.0 * metrics.get("dists", 0.0)
        - 25.0 * metrics.get("lpips", 0.0)
    )


SOUP_ALPHAS: Tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)
SSIM_GUARDRAIL: float = 0.003


def _passes_ci_guardrail(
    cand_metrics: Dict[str, float],
    cand_per_img_psnr: np.ndarray,
    stage1_val_ssim: float,
    stage1_per_img_psnr: np.ndarray,
    val_clusters: Optional[List[str]],
    psnr_guardrail: float = 0.35,
    ssim_guardrail: float = SSIM_GUARDRAIL,
) -> Tuple[bool, Dict[str, float]]:
    """CI-aware Stage-2 / soup guardrail requiring artist-clustered ci95_lo >= -psnr_guardrail and SSIM retention."""
    diffs = cand_per_img_psnr - stage1_per_img_psnr
    if np.allclose(diffs, 0.0):
        ci = {
            "mean_delta": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
            "p_value": 1.0,
            "n_clusters": len(set(val_clusters)) if val_clusters else len(diffs),
            "n_frames": int(len(diffs)),
        }
    else:
        ci = _paired_bootstrap_ci(diffs, clusters=val_clusters)
    ok = (ci["ci95_lo"] >= -psnr_guardrail) and (cand_metrics["ssim"] >= stage1_val_ssim - ssim_guardrail)
    return ok, ci


@torch.no_grad()
def evaluate_clean_frames(
    model: ArtCNNRGB,
    frames: List[np.ndarray],
    device: torch.device,
    scale: int = 2,
    lpips_fn: Optional[AlexNetLPIPS] = None,
    dists_fn: Optional[DISTS] = None,
    return_per_image: bool = False,
) -> Dict[str, float] | Tuple[Dict[str, float], np.ndarray]:
    model.eval()
    kernels = [cv2.INTER_AREA, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4]
    psnrs, ssims, lpipss, distss = [], [], [], []
    per_img_psnr: List[float] = []
    for hr in frames:
        h, w, _ = hr.shape
        hr_t = torch.from_numpy(hr.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(device)
        img_p: List[float] = []
        for interp in kernels:
            lr = cv2.resize(hr, (w // scale, h // scale), interpolation=interp)
            lr_t = torch.from_numpy(lr.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(lr_t)
            pred = pred.float().clamp(0.0, 1.0)
            mse = float(F.mse_loss(pred, hr_t).item())
            p_val = 10.0 * math.log10(1.0 / max(mse, 1e-12))
            psnrs.append(p_val)
            img_p.append(p_val)
            ssims.append(float(ssim_map(pred, hr_t)[0].mean().item()))
            if lpips_fn is not None:
                lpipss.append(float(lpips_fn(pred, hr_t).mean().item()))
            if dists_fn is not None:
                distss.append(float(dists_fn(pred, hr_t).mean().item()))
        per_img_psnr.append(float(np.mean(img_p)))
    out: Dict[str, float] = {"psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims))}
    if lpipss:
        out["lpips"] = float(np.mean(lpipss))
    if distss:
        out["dists"] = float(np.mean(distss))
    out["pareto"] = _pareto_score(out)
    if return_per_image:
        return out, np.array(per_img_psnr, dtype=np.float64)
    return out


@torch.no_grad()
def run_dev_pareto_soup(
    stage1_npz: Path,
    stage2_npz: Path,
    output_npz: Path,
    val_frames: List[np.ndarray],
    device: torch.device,
    scale: int,
    lpips_fn: Optional[AlexNetLPIPS],
    dists_fn: Optional[DISTS],
    psnr_guardrail: float = 0.35,
    val_clusters: Optional[List[str]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Sweep 5-point coarse weight-space interpolation alpha between Stage-1 and Stage-2 with CI-aware guardrails."""
    with np.load(stage1_npz) as d1, np.load(stage2_npz) as d2:
        s1 = {k: d1[k].copy() for k in d1.files}
        s2 = {k: d2[k].copy() for k in d2.files}

    cfg_dict = json.loads(str(s2["config"].item()))
    cfg = ArtCNNRGBConfig(**cfg_dict)
    eval_model = ArtCNNRGB(cfg, use_ecb=False).to(device).eval()

    alphas = list(SOUP_ALPHAS)
    rows: List[Tuple[float, Dict[str, float], np.ndarray, Dict[str, np.ndarray]]] = []

    print(f"\n=== Dev Pareto Model Soup ({stage1_npz.name} <-> {stage2_npz.name}) ===", flush=True)
    for alpha in alphas:
        blended: Dict[str, np.ndarray] = {"config": s2["config"]}
        for k in s2:
            if k == "config":
                continue
            blended[k] = ((1.0 - alpha) * s1[k].astype(np.float64) + alpha * s2[k].astype(np.float64)).astype(np.float32)

        eval_model.conv0.conv.weight.copy_(torch.from_numpy(blended["conv0.W"]).to(device))
        eval_model.conv0.conv.bias.copy_(torch.from_numpy(blended["conv0.b"]).to(device))
        for i, layer in enumerate(eval_model.internal):
            layer.conv.weight.copy_(torch.from_numpy(blended[f"internal.{i}.W"]).to(device))
            layer.conv.bias.copy_(torch.from_numpy(blended[f"internal.{i}.b"]).to(device))
        for i, p in enumerate(eval_model.prelus):
            p.copy_(torch.from_numpy(blended[f"prelu.{i}"]).to(device))
        eval_model.mix_global.conv.weight.copy_(torch.from_numpy(blended["mix_global.W"]).to(device))
        eval_model.mix_global.conv.bias.copy_(torch.from_numpy(blended["mix_global.b"]).to(device))
        eval_model.features.conv.weight.copy_(torch.from_numpy(blended["features.W"]).to(device))
        eval_model.features.conv.bias.copy_(torch.from_numpy(blended["features.b"]).to(device))

        metrics, per_img_psnr = evaluate_clean_frames(
            eval_model, val_frames, device, scale=scale, lpips_fn=lpips_fn, dists_fn=dists_fn, return_per_image=True
        )
        rows.append((alpha, metrics, per_img_psnr, blended))

    stage1_ssim = rows[0][1]["ssim"]
    stage1_per_img_psnr = rows[0][2]
    eligible: List[Tuple[float, Dict[str, float], np.ndarray, Dict[str, np.ndarray]]] = []
    for row in rows:
        alpha, metrics, per_img_psnr, _ = row
        ok, ci = _passes_ci_guardrail(
            metrics,
            per_img_psnr,
            stage1_val_ssim=stage1_ssim,
            stage1_per_img_psnr=stage1_per_img_psnr,
            val_clusters=val_clusters,
            psnr_guardrail=psnr_guardrail,
        )
        if ok:
            eligible.append(row)
        lp_s = f" lpips={metrics['lpips']:.5f}" if "lpips" in metrics else ""
        ds_s = f" dists={metrics['dists']:.5f}" if "dists" in metrics else ""
        print(
            f"  alpha={alpha:4.2f}  psnr={metrics['psnr']:.3f} (ci95_lo={ci['ci95_lo']:+.3f})  "
            f"ssim={metrics['ssim']:.5f}{lp_s}{ds_s}  pareto={metrics['pareto']:.3f}  guard={'PASS' if ok else 'FAIL'}",
            flush=True,
        )

    best_alpha, best_metrics, _, best_sd = max(eligible or [rows[0]], key=lambda r: r[1]["pareto"])
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_npz, **best_sd)
    print(
        f"Selected dev soup alpha={best_alpha:.2f} (psnr={best_metrics['psnr']:.3f}, "
        f"ci95_lo>={-psnr_guardrail:+.2f}, ssim>={stage1_ssim - SSIM_GUARDRAIL:.5f}, "
        f"pareto={best_metrics['pareto']:.3f}) -> {output_npz}",
        flush=True,
    )
    return best_alpha, best_metrics


def load_manifest_paths(
    manifest_path: Path, frames_dir: Path, limit: Optional[int] = None, exclude_group: Optional[str] = None
) -> Tuple[List[Path], List[float]]:
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths: List[Path] = []
    weights: List[float] = []
    for e in entries:
        if exclude_group and e.get("group") == exclude_group:
            continue
        p = frames_dir / e["file"]
        if p.exists():
            paths.append(p)
            weights.append(float(e.get("edge_weight", 1.0)) + 1.0)
    if limit is not None and limit > 0:
        paths = paths[:limit]
        weights = weights[:limit]
    return paths, weights


def load_frames_from_manifest(
    manifest_path: Path, frames_dir: Path, limit: Optional[int] = None, exclude_group: Optional[str] = None, scale: int = 2
) -> List[np.ndarray]:
    paths, _ = load_manifest_paths(manifest_path, frames_dir, limit=limit, exclude_group=exclude_group)
    with ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(lambda p: _load_rgb_frame(p, scale=scale), paths))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--train-frames", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--val-frames", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=["c", "r"], default="c")
    parser.add_argument("--filters", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--scale", type=int, choices=[2, 4], default=2)
    parser.add_argument("--skip-mode", choices=["bilinear", "catmull_rom"], default="bilinear")
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1, help="Stage 1: fidelity+KD; Stage 2: perceptual+LDL+QAT")
    parser.add_argument("--init-from", type=Path, default=None, help="Losslessly initialize weights from a folded .npz checkpoint")
    parser.add_argument("--teacher", type=Path, default=None, help="Optional frozen ArtCNNRGB teacher .npz for distillation")
    parser.add_argument("--teacher-weight", type=float, default=0.35)
    parser.add_argument("--teacher-edge-weight", type=float, default=0.08)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--batch-final", type=int, default=0, help="Optional batch size during progressive patch phase (0 = same as --batch)")
    parser.add_argument("--patch", type=int, default=128)
    parser.add_argument("--patch-final", type=int, default=0, help="Progressive larger HR patch size for final fraction of steps (0 = disabled)")
    parser.add_argument("--patch-final-frac", type=float, default=0.20, help="Fraction of final steps to use --patch-final")
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--ecb", action="store_true")
    parser.add_argument("--qat-frac", type=float, default=None, help="Fraction of final steps with FP16 QAT (default 0.0 in Stage 1, 0.5 in Stage 2)")
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--val-limit", type=int, default=0, help="Cap val frames (0 = use all)")
    parser.add_argument("--exclude-group", type=str, default=None)
    parser.add_argument("--lazy", action="store_true", help="Load training PNGs lazily from disk with LRU cache")
    parser.add_argument("--patch-bank", type=Path, default=None, help="Pre-extracted uint8 .npy memmap patch bank for zero-PNG-decode training")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--use-dists", action="store_true", help="Enable DISTS in Stage 2 (enabled automatically in Stage 2 if weights exist)")
    parser.add_argument("--dists-weight", type=float, default=0.025)
    parser.add_argument("--lpips-weight", type=float, default=0.03)
    parser.add_argument("--ldl-weight", type=float, default=0.50)
    parser.add_argument("--dists-every", type=int, default=1, help="Apply DISTS/LPIPS loss every N steps (scales weight by N)")
    parser.add_argument("--psnr-guardrail", type=float, default=0.35, help="Max PSNR drop vs Stage-1 allowed during Stage-2 / soup selection")
    parser.add_argument("--soup-with", type=Path, default=None, help="After Stage 2, sweep dev Pareto soup with this Stage-1 .npz and save best to --output")
    parser.add_argument("--stage2-raw-output", type=Path, default=None, help="Optional path to also save raw best Stage-2 .npz before souping")
    parser.add_argument("--compile", action="store_true", help="Compile model and perceptual losses with torch.compile")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.patch % args.scale != 0:
        raise ValueError(f"--patch ({args.patch}) must be divisible by --scale ({args.scale})")
    if args.patch_final > 0 and args.patch_final % args.scale != 0:
        raise ValueError(f"--patch-final ({args.patch_final}) must be divisible by --scale ({args.scale})")

    qat_frac = args.qat_frac if args.qat_frac is not None else (0.5 if args.stage == 2 else 0.0)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_entries_all = json.loads(args.val_manifest.read_text(encoding="utf-8"))
    val_entries = [e for e in val_entries_all if (args.val_frames / e["file"]).exists()]
    if args.val_limit and args.val_limit > 0:
        val_entries = val_entries[: args.val_limit]
    val_clusters = _build_artist_clusters(val_entries)
    with ThreadPoolExecutor(max_workers=8) as ex:
        val_frames = list(ex.map(lambda e: _load_rgb_frame(args.val_frames / e["file"], scale=args.scale), val_entries))
    train_paths, train_weights = load_manifest_paths(
        args.train_manifest, args.train_frames, exclude_group=args.exclude_group
    )
    train_frames_ram: Optional[List[np.ndarray]] = None
    if args.patch_bank is not None:
        print(f"Using PatchBankDataset ({args.patch_bank}) + {len(val_frames)} val frames on {device}", flush=True)
    elif not args.lazy:
        print(f"Loading {len(train_paths)} training frames into RAM from {args.train_frames}...", flush=True)
        train_frames_ram = load_frames_from_manifest(
            args.train_manifest, args.train_frames, exclude_group=args.exclude_group, scale=args.scale
        )
        print(f"Loaded {len(train_frames_ram)} train frames, {len(val_frames)} val frames on {device}", flush=True)
    else:
        print(f"Using LazyCleanPatchDataset over {len(train_paths)} train PNGs, {len(val_frames)} val frames on {device}", flush=True)

    def _build_loader(patch_size: int, num_steps: int, batch_size: int, loader_seed: int) -> DataLoader:
        if args.patch_bank is not None:
            ds: Dataset = PatchBankDataset(
                args.patch_bank, patch_size, num_steps, batch_size, loader_seed, scale=args.scale
            )
            nw = args.num_workers if device.type == "cuda" else 0
            return DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=nw,
                pin_memory=(device.type == "cuda"),
                persistent_workers=(nw > 0),
                prefetch_factor=(4 if nw > 0 else None),
                drop_last=True,
            )
        if args.lazy:
            ds: Dataset = LazyCleanPatchDataset(
                train_paths, train_weights, patch_size, num_steps, batch_size, loader_seed, scale=args.scale
            )
            nw = args.num_workers if device.type == "cuda" else 0
            return DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=nw,
                pin_memory=(device.type == "cuda"),
                persistent_workers=(nw > 0),
                drop_last=True,
            )
        assert train_frames_ram is not None
        ds = CleanPatchDataset(train_frames_ram, patch_size, num_steps, batch_size, loader_seed, scale=args.scale)
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )

    cfg = _make_config(args.family, args.filters, args.blocks, args.scale, args.skip_mode)
    model = ArtCNNRGB(cfg, use_ecb=args.ecb).to(device)
    if args.init_from is not None:
        init_model_from_npz(model, args.init_from)
        print(f"Initialized {cfg.arch_name()} (scale={args.scale}, skip={args.skip_mode}, ecb={args.ecb}) from {args.init_from}", flush=True)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    train_model = torch.compile(model) if (args.compile and device.type == "cuda") else model

    teacher: Optional[torch.nn.Module] = None
    if args.teacher is not None:
        teacher_raw = ArtCNNRGB.from_npz(args.teacher).to(device).eval()
        if teacher_raw.config.scale != args.scale:
            raise ValueError(f"Teacher scale ({teacher_raw.config.scale}) != student scale ({args.scale})")
        teacher_raw.requires_grad_(False)
        if device.type == "cuda":
            teacher_raw = teacher_raw.to(memory_format=torch.channels_last)
            teacher = torch.compile(teacher_raw) if args.compile else teacher_raw
        else:
            teacher = teacher_raw
        print(
            f"Enabled frozen teacher distillation ({teacher_raw.config.arch_name()} from {args.teacher}, "
            f"w={args.teacher_weight}, edge_w={args.teacher_edge_weight})",
            flush=True,
        )

    # Load perceptual evaluators (always used for dev eval if weights exist; used in loss only in Stage 2)
    val_dists_fn: Optional[DISTS] = None
    train_dists_fn: Optional[torch.nn.Module] = None
    dists_w = find_dists_weights()
    if dists_w:
        val_dists_fn = DISTS(*dists_w).to(device).eval()
        if device.type == "cuda":
            val_dists_fn = val_dists_fn.to(memory_format=torch.channels_last)
        if args.stage == 2 and args.dists_weight > 0:
            train_dists_fn = torch.compile(val_dists_fn) if (args.compile and device.type == "cuda") else val_dists_fn
            print(f"Enabled Stage-2 DISTS loss (weight={args.dists_weight}, every={args.dists_every}) from {dists_w[1]}", flush=True)
    elif args.stage == 2:
        print("WARNING: Stage 2 requested but DISTS weights not found; continuing without DISTS.", flush=True)

    val_lpips_fn: Optional[AlexNetLPIPS] = None
    train_lpips_fn: Optional[torch.nn.Module] = None
    lpips_w = find_lpips_weights()
    if lpips_w:
        val_lpips_fn = AlexNetLPIPS(*lpips_w).to(device).eval()
        if device.type == "cuda":
            val_lpips_fn = val_lpips_fn.to(memory_format=torch.channels_last)
        if args.stage == 2 and args.lpips_weight > 0:
            train_lpips_fn = torch.compile(val_lpips_fn) if (args.compile and device.type == "cuda") else val_lpips_fn
            print(f"Enabled Stage-2 AlexNetLPIPS loss (weight={args.lpips_weight}, every={args.dists_every}) from {lpips_w[1]}", flush=True)
    elif args.stage == 2:
        print("WARNING: Stage 2 requested but LPIPS weights not found; continuing without LPIPS.", flush=True)

    # Frozen Stage-1 reference model for LDL artifact loss and CI-aware Stage-2 guardrail
    stage1_ref: Optional[torch.nn.Module] = None
    stage1_val_psnr: Optional[float] = None
    stage1_val_ssim: Optional[float] = None
    stage1_per_img_psnr: Optional[np.ndarray] = None
    if args.stage == 2 and args.init_from is not None:
        ref_raw = ArtCNNRGB.from_npz(args.init_from).to(device).eval()
        ref_raw.requires_grad_(False)
        ref_metrics, stage1_per_img_psnr = evaluate_clean_frames(
            ref_raw,
            val_frames,
            device,
            scale=args.scale,
            lpips_fn=val_lpips_fn,
            dists_fn=val_dists_fn,
            return_per_image=True,
        )
        stage1_val_psnr = ref_metrics["psnr"]
        stage1_val_ssim = ref_metrics["ssim"]
        lp_s = f" lpips={ref_metrics['lpips']:.5f}" if "lpips" in ref_metrics else ""
        ds_s = f" dists={ref_metrics['dists']:.5f}" if "dists" in ref_metrics else ""
        print(
            f"Stage-1 reference ({args.init_from.name}): val_psnr={stage1_val_psnr:.3f} "
            f"val_ssim={stage1_val_ssim:.5f}{lp_s}{ds_s} "
            f"(CI guardrail: ci95_lo>={-args.psnr_guardrail:+.2f}, ssim>={stage1_val_ssim - SSIM_GUARDRAIL:.5f})",
            flush=True,
        )
        if device.type == "cuda":
            ref_raw = ref_raw.to(memory_format=torch.channels_last)
            stage1_ref = torch.compile(ref_raw) if args.compile else ref_raw
        else:
            stage1_ref = ref_raw

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.03)

    # Progressive patch schedule
    phases: List[Tuple[int, int, int, int]] = []  # (patch, steps, batch, seed_offset)
    if args.patch_final > args.patch and args.patch_final_frac > 0.0:
        steps_p2 = max(1, int(round(args.steps * args.patch_final_frac)))
        steps_p1 = max(0, args.steps - steps_p2)
        if steps_p1 > 0:
            phases.append((args.patch, steps_p1, args.batch, 0))
        phases.append((args.patch_final, steps_p2, args.batch_final or args.batch, 777))
        print(f"Progressive patch schedule: {[(p, s, b) for p, s, b, _ in phases]}", flush=True)
    else:
        phases.append((args.patch, args.steps, args.batch, 0))

    raw_ckpt_out = args.stage2_raw_output if (args.stage2_raw_output is not None) else args.output
    if args.soup_with is not None and args.stage2_raw_output is None:
        raw_ckpt_out = args.output.with_suffix(".stage2_raw.npz")

    best_score = -1e9
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_fallback_psnr = -1e9
    best_fallback_state: Optional[Dict[str, torch.Tensor]] = None
    best_metrics: Optional[Dict[str, float]] = None

    qat_start = int(args.steps * (1.0 - qat_frac)) if qat_frac > 0.0 else (args.steps + 1)
    rng = np.random.default_rng(args.seed)
    kernel_probs = [0.30, 0.30, 0.10, 0.30]  # area, bicubic, bilinear, lanczos4
    t0 = time.time()
    step = 0

    for phase_idx, (cur_patch, cur_steps, cur_batch, seed_off) in enumerate(phases, start=1):
        if len(phases) > 1:
            print(f"--- Phase {phase_idx}/{len(phases)}: patch={cur_patch}, steps={cur_steps}, batch={cur_batch} ---", flush=True)
        loader = _build_loader(cur_patch, cur_steps, cur_batch, args.seed + seed_off)
        for hr in loader:
            step += 1
            model.train()
            model.qat_fp16 = step >= qat_start
            hr = hr.to(device, non_blocking=True)
            if device.type == "cuda":
                hr = hr.contiguous(memory_format=torch.channels_last)
            mode = int(rng.choice(4, p=kernel_probs))
            lr = clean_downscale_batch(hr, mode, scale=args.scale)
            if device.type == "cuda":
                lr = lr.contiguous(memory_format=torch.channels_last)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = train_model(lr)
            pred_f = pred.float()

            charb = torch.sqrt((pred_f - hr) ** 2 + 1e-6).mean()
            edge = sobel_edge_loss(
                pred_f.reshape(-1, 1, pred_f.shape[2], pred_f.shape[3]),
                hr.reshape(-1, 1, hr.shape[2], hr.shape[3]),
            )
            fft_l = fft_magnitude_loss(pred_f, hr)
            ssim_l = ssim_loss(pred_f.clamp(0.0, 1.0), hr)
            loss = charb + 0.12 * edge + 0.04 * fft_l + 0.04 * ssim_l

            if teacher is not None:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        t_pred = teacher(lr).float().clamp(0.0, 1.0)
                kd_charb = torch.sqrt((pred_f - t_pred) ** 2 + 1e-6).mean()
                kd_edge = sobel_edge_loss(
                    pred_f.reshape(-1, 1, pred_f.shape[2], pred_f.shape[3]),
                    t_pred.reshape(-1, 1, t_pred.shape[2], t_pred.shape[3]),
                )
                loss = loss + args.teacher_weight * kd_charb + args.teacher_edge_weight * kd_edge

            if args.stage == 2:
                if stage1_ref is not None and args.ldl_weight > 0.0:
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            ref_pred = stage1_ref(lr).float().clamp(0.0, 1.0)
                    loss = loss + args.ldl_weight * ldl_artifact_loss(pred_f, ref_pred, hr)

                every = max(1, args.dists_every)
                if step % every == 0:
                    pred_c = pred_f.clamp(0.0, 1.0)
                    if train_dists_fn is not None:
                        loss = loss + (args.dists_weight * every) * train_dists_fn(pred_c, hr).mean()
                    if train_lpips_fn is not None:
                        loss = loss + (args.lpips_weight * every) * train_lpips_fn(pred_c, hr).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            with torch.no_grad():
                decay = min(0.995, (1.0 + step) / (10.0 + step))
                for k, v in model.state_dict().items():
                    ema_state[k].mul_(decay).add_(v, alpha=1.0 - decay)

            if step % 500 == 0 and step % args.eval_every != 0 and step != args.steps:
                dt = time.time() - t0
                print(
                    f"[{cfg.arch_name()} s{args.stage} {args.scale}x] step {step}/{args.steps} "
                    f"({dt:.1f}s, {step/max(dt,1e-6):.1f} it/s) loss={loss.item():.4f}",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                saved = {k: v.clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_state)
                metrics, cand_per_img_psnr = evaluate_clean_frames(
                    model,
                    val_frames,
                    device,
                    scale=args.scale,
                    lpips_fn=(val_lpips_fn if args.stage == 2 else None),
                    dists_fn=(val_dists_fn if args.stage == 2 else None),
                    return_per_image=True,
                )
                dt = time.time() - t0
                if args.stage == 1:
                    sel_score = metrics["psnr"]
                    passes_guard = True
                    ci_s = ""
                else:
                    sel_score = metrics["pareto"]
                    if stage1_per_img_psnr is not None and stage1_val_ssim is not None:
                        passes_guard, ci = _passes_ci_guardrail(
                            metrics,
                            cand_per_img_psnr,
                            stage1_val_ssim=stage1_val_ssim,
                            stage1_per_img_psnr=stage1_per_img_psnr,
                            val_clusters=val_clusters,
                            psnr_guardrail=args.psnr_guardrail,
                        )
                        ci_s = f" ci95_lo={ci['ci95_lo']:+.3f} guard={'PASS' if passes_guard else 'FAIL'}"
                    else:
                        passes_guard = True
                        ci_s = ""

                lp_s = f" val_lpips={metrics['lpips']:.5f}" if "lpips" in metrics else ""
                ds_s = f" val_dists={metrics['dists']:.5f}" if "dists" in metrics else ""
                print(
                    f"[{cfg.arch_name()} s{args.stage} {args.scale}x] step {step}/{args.steps} ({dt:.1f}s) "
                    f"loss={loss.item():.4f} val_psnr={metrics['psnr']:.3f} val_ssim={metrics['ssim']:.5f}"
                    f"{lp_s}{ds_s} pareto={metrics['pareto']:.3f}{ci_s}",
                    flush=True,
                )

                if metrics["psnr"] > best_fallback_psnr:
                    best_fallback_psnr = metrics["psnr"]
                    best_fallback_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}

                if passes_guard and sel_score > best_score:
                    best_score = sel_score
                    best_metrics = metrics
                    best_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}
                    model.load_state_dict(best_state)
                    model.export_npz(raw_ckpt_out)
                model.load_state_dict(saved)
        del loader

    if best_state is None:
        print("WARNING: No Stage-2 checkpoint passed PSNR guardrail; falling back to highest-PSNR EMA state.", flush=True)
        best_state = best_fallback_state
    assert best_state is not None
    model.load_state_dict(best_state)
    model.export_npz(raw_ckpt_out)
    if best_metrics is not None:
        print(
            f"Saved best {cfg.arch_name()} (stage={args.stage}, scale={args.scale}x, "
            f"val_psnr={best_metrics['psnr']:.3f}, pareto={best_metrics['pareto']:.3f}) -> {raw_ckpt_out}",
            flush=True,
        )
    else:
        print(f"Saved fallback {cfg.arch_name()} -> {raw_ckpt_out}", flush=True)

    if args.soup_with is not None:
        run_dev_pareto_soup(
            stage1_npz=args.soup_with,
            stage2_npz=raw_ckpt_out,
            output_npz=args.output,
            val_frames=val_frames,
            device=device,
            scale=args.scale,
            lpips_fn=val_lpips_fn,
            dists_fn=val_dists_fn,
            psnr_guardrail=args.psnr_guardrail,
            val_clusters=val_clusters,
        )


if __name__ == "__main__":
    main()
