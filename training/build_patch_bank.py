# SPDX-FileCopyrightText: 2026 perennialtech contributors
# SPDX-License-Identifier: MIT

"""Pre-extract an uncompressed uint8 memmap HR patch bank for high-throughput GPU training.

Decodes each training PNG once in parallel and writes a single (N, P, P, 3) uint8 .npy
array of edge-aware HR crops so multi-stage training runs at full GPU saturation with
zero per-step PNG decoding overhead.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import List, Tuple

import cv2
import numpy as np


def _extract_crops_one(args: Tuple[Path, int, int, int]) -> List[np.ndarray]:
    path, patch_size, n_crops, seed = args
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    if h < patch_size or w < patch_size:
        rgb = cv2.resize(rgb, (max(w, patch_size), max(h, patch_size)), interpolation=cv2.INTER_CUBIC)
        h, w, _ = rgb.shape

    rng = np.random.default_rng(seed)
    crops: List[np.ndarray] = []
    max_y = (h - patch_size) // 4
    max_x = (w - patch_size) // 4
    for _ in range(n_crops):
        best_crop = None
        best_score = -1.0
        trials = 2 if rng.random() < 0.75 else 1
        for _ in range(trials):
            y = int(rng.integers(0, max_y + 1)) * 4
            x = int(rng.integers(0, max_x + 1)) * 4
            crop = rgb[y : y + patch_size, x : x + patch_size]
            score = float(np.abs(np.diff(crop.astype(np.int16), axis=1)).mean())
            if score > best_score:
                best_score = score
                best_crop = crop
        assert best_crop is not None
        crops.append(np.ascontiguousarray(best_crop, dtype=np.uint8))
    return crops


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--crops-per-image", type=int, default=12)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    entries = json.loads(args.manifest.read_text(encoding="utf-8"))
    tasks = []
    for idx, e in enumerate(entries):
        p = args.frames_dir / e["file"]
        if not p.exists():
            raise FileNotFoundError(f"Missing frame in manifest: {p}")
        tasks.append((p, args.patch_size, args.crops_per_image, args.seed * 1_000_003 + idx))

    total_crops = len(tasks) * args.crops_per_image
    gb = (total_crops * args.patch_size * args.patch_size * 3) / (1024 ** 3)
    print(f"Building patch bank: {len(tasks)} images x {args.crops_per_image} crops = {total_crops:,} ({gb:.2f} GiB) -> {args.output}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(
        str(args.output),
        mode="w+",
        dtype=np.uint8,
        shape=(total_crops, args.patch_size, args.patch_size, 3),
    )

    write_idx = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, crops in enumerate(ex.map(_extract_crops_one, tasks), start=1):
            for c in crops:
                mm[write_idx] = c
                write_idx += 1
            if i % 500 == 0 or i == len(tasks):
                mm.flush()
                print(f"  [{i}/{len(tasks)}] wrote {write_idx:,}/{total_crops:,} crops ({time.time() - t0:.1f}s)", flush=True)
    mm.flush()
    del mm
    print(f"Done: {args.output} ({write_idx:,} crops in {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
