# SPDX-FileCopyrightText: 2026 perennialtech contributors
# SPDX-License-Identifier: MIT

"""Build an artist-disjoint, style-stratified lossless PNG dataset from deepghs/danbooru2024-sfw.

Streams metadata.parquet (or reads a local copy), filters for clean high-resolution
original PNG anime illustrations, fetches exact byte ranges from images/XXXX.tar
using images/XXXX.json indices, enforces pixel-level quality gates (alpha, chroma,
8x8 JPEG blockiness, high-frequency sharpness, clean Lanczos-3 cap at 2048px), and
verifies exact SHA-256 and perceptual dHash disjointness across train/val/holdout.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import math
from pathlib import Path
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import pyarrow.parquet as pq

REPO_BASE = "https://huggingface.co/datasets/deepghs/danbooru2024-sfw/resolve/main"
USER_AGENT = "ArtCNN-Dataset-Builder/1.0"

EXCLUDE_TAGS = (
    "ai_generated",
    "ai-assisted",
    "jpeg_artifacts",
    "lowres",
    "scan",
    "photo",
    "photo_\\(medium\\)",
    "photo_background",
    "3d",
    "pixel_art",
    "sketch",
    "oekaki",
    "monochrome",
    "greyscale",
    "manga",
    "comic",
    "4koma",
    "2koma",
    "animated",
    "multiple_views",
    "character_sheet",
    "reference_sheet",
)

CEL_FLAT_TAGS = (
    "flat_color",
    "cel_shading",
    "anime_coloring",
    "official_art",
    "anime_screenshot",
    "visual_novel",
)

PAINTERLY_SCENIC_TAGS = (
    "scenery",
    "detailed_background",
    "painterly",
    "landscape",
    "outdoors",
)


def _fetch_bytes(url: str, start: Optional[int] = None, end: Optional[int] = None, retries: int = 4) -> Tuple[bytes, Any]:
    headers = {"User-Agent": USER_AGENT}
    if start is not None and end is not None:
        headers["Range"] = f"bytes={start}-{end}"
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read(), resp.headers
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


class _HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str, size: int):
        self.url = url
        self.size = size
        self.pos = 0

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == -1:
            n = self.size - self.pos
        if n <= 0:
            return b""
        end = min(self.size - 1, self.pos + n - 1)
        data, _ = _fetch_bytes(self.url, self.pos, end)
        self.pos += len(data)
        return data

    def readinto(self, b: bytearray) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True


def _has_any_tag(series: pd.Series, tags: Tuple[str, ...]) -> pd.Series:
    pat = r"(?:^| )(?:" + "|".join(tags) + r")(?: |$)"
    return series.str.contains(pat, regex=True, na=False)


def _blockiness_8x8(gray: np.ndarray) -> float:
    h, w = gray.shape
    if h < 64 or w < 64:
        return 1.0
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    bx = float(dx[:, 7::8].mean())
    ix = float(np.delete(dx, slice(7, None, 8), axis=1).mean())
    by = float(dy[7::8, :].mean())
    iy = float(np.delete(dy, slice(7, None, 8), axis=0).mean())
    return 0.5 * (bx / max(ix, 1e-6) + by / max(iy, 1e-6))


def _high_freq_ratio(gray: np.ndarray) -> float:
    dx1 = float(np.abs(np.diff(gray, axis=1)).mean())
    dy1 = float(np.abs(np.diff(gray, axis=0)).mean())
    g2 = gray[::2, ::2]
    dx2 = float(np.abs(np.diff(g2, axis=1)).mean())
    dy2 = float(np.abs(np.diff(g2, axis=0)).mean())
    return (dx1 + dy1) / max(dx2 + dy2, 1e-6)


def _dhash64(rgb: np.ndarray) -> int:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def _hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def load_candidate_metadata(
    parquet_path: Optional[Path],
    num_shards: int,
    min_side: int,
    min_score: int,
    seed: int,
) -> pd.DataFrame:
    cols = [
        "id",
        "file_ext",
        "image_width",
        "image_height",
        "score",
        "tag_string",
        "tag_string_artist",
        "pixiv_id",
        "md5",
    ]
    if parquet_path is not None and parquet_path.is_file():
        print(f"Reading local metadata parquet: {parquet_path}", flush=True)
        pf = pq.ParquetFile(parquet_path)
    else:
        url = f"{REPO_BASE}/metadata.parquet"
        print(f"Streaming metadata parquet via HTTP Range: {url}", flush=True)
        _, hdrs = _fetch_bytes(url, 0, 0)
        total_size = int(hdrs["Content-Range"].split("/")[-1])
        pf = pq.ParquetFile(_HTTPRangeFile(url, total_size))

    rng = np.random.default_rng(seed)
    chosen_shards = set(int(x) for x in rng.choice(1000, size=min(num_shards, 1000), replace=False))
    print(f"Selected {len(chosen_shards)} shards for candidate pool", flush=True)

    chunks = []
    for rg in range(pf.metadata.num_row_groups):
        t0 = time.time()
        df = pf.read_row_group(rg, columns=cols).to_pandas(ignore_metadata=True)
        df = df[df["file_ext"] == "png"]
        df = df[(df["id"] % 1000).isin(chosen_shards)]
        if df.empty:
            continue
        min_s = np.minimum(df["image_width"], df["image_height"])
        max_s = np.maximum(df["image_width"], df["image_height"])
        ar = max_s / np.maximum(min_s, 1)
        df = df[(min_s >= min_side) & (ar <= 2.5) & (df["score"] >= min_score)]
        if df.empty:
            continue
        tags = df["tag_string"].fillna("")
        df = df[~_has_any_tag(tags, EXCLUDE_TAGS)].copy()
        if df.empty:
            continue
        tags = df["tag_string"].fillna("")
        is_cel = _has_any_tag(tags, CEL_FLAT_TAGS)
        is_scenic = _has_any_tag(tags, PAINTERLY_SCENIC_TAGS)
        bucket = np.where(is_cel, "cel_flat", np.where(is_scenic, "painterly_scenic", "standard"))
        df["bucket"] = bucket
        df["artist"] = df["tag_string_artist"].fillna("").str.strip()
        df["shard"] = (df["id"] % 1000).astype(int)
        chunks.append(df[["id", "shard", "image_width", "image_height", "score", "bucket", "artist", "pixiv_id", "md5"]])
        print(f"  row_group {rg + 1}/{pf.metadata.num_row_groups}: kept {len(df):,} candidates ({time.time() - t0:.1f}s)", flush=True)

    out = pd.concat(chunks, ignore_index=True)
    out = out.drop_duplicates(subset=["id"]).drop_duplicates(subset=["md5"])
    print(f"Total clean candidate PNGs across {len(chosen_shards)} shards: {len(out):,}", flush=True)
    print(out["bucket"].value_counts().to_string(), flush=True)
    return out


def fetch_shard_indices(shards: List[int], workers: int = 16) -> Dict[int, Dict[str, Any]]:
    indices: Dict[int, Dict[str, Any]] = {}

    def _one(s: int) -> Tuple[int, Dict[str, Any]]:
        url = f"{REPO_BASE}/images/{s:04d}.json"
        raw, _ = _fetch_bytes(url)
        data = json.loads(raw.decode("utf-8"))
        return s, data.get("files", data)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, s) for s in shards]
        for fut in as_completed(futs):
            s, files = fut.result()
            indices[s] = files
    return indices


def plan_artist_disjoint_candidates(
    df: pd.DataFrame,
    train_targets: Dict[str, int],
    val_targets: Dict[str, int],
    holdout_targets: Dict[str, int],
    max_per_artist_train: int,
    oversample: float,
    seed: int,
) -> Dict[str, List[Dict[str, Any]]]:
    rng = np.random.default_rng(seed)

    # Strict artist-disjoint partitioning: only known-artist rows eligible for holdout & val
    known = df[df["artist"] != ""].copy()
    artists = known["artist"].unique().copy()
    rng.shuffle(artists)

    # Reserve ~15% of known artists for holdout, ~8% for val, rest + unknown artists for train
    n_art = len(artists)
    n_hold_art = max(400, int(n_art * 0.15))
    n_val_art = max(200, int(n_art * 0.08))
    hold_artists = set(artists[:n_hold_art])
    val_artists = set(artists[n_hold_art : n_hold_art + n_val_art])
    train_artists = set(artists[n_hold_art + n_val_art :])

    assert hold_artists.isdisjoint(val_artists)
    assert hold_artists.isdisjoint(train_artists)
    assert val_artists.isdisjoint(train_artists)

    def _sample_split(
        sub: pd.DataFrame,
        targets: Dict[str, int],
        max_per_artist: int,
    ) -> List[Dict[str, Any]]:
        chosen = []
        used_ids = set()
        for bucket, target in targets.items():
            need = int(math.ceil(target * oversample))
            bdf = sub[sub["bucket"] == bucket].copy()
            # Deterministic shuffle with mild preference for higher scores
            bdf = bdf.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1)))
            artist_counts: Counter[str] = Counter()
            picked = 0
            for row in bdf.itertuples(index=False):
                if row.id in used_ids:
                    continue
                if row.artist and artist_counts[row.artist] >= max_per_artist:
                    continue
                used_ids.add(row.id)
                if row.artist:
                    artist_counts[row.artist] += 1
                chosen.append(
                    {
                        "id": int(row.id),
                        "shard": int(row.shard),
                        "bucket": str(row.bucket),
                        "artist": str(row.artist),
                        "pixiv_id": int(row.pixiv_id) if pd.notna(row.pixiv_id) else None,
                        "score": int(row.score),
                        "md5": str(row.md5),
                    }
                )
                picked += 1
                if picked >= need:
                    break
        return chosen

    hold_df = known[known["artist"].isin(hold_artists)]
    val_df = known[known["artist"].isin(val_artists)]
    train_df = df[(df["artist"].isin(train_artists)) | (df["artist"] == "")]

    return {
        "holdout": _sample_split(hold_df, holdout_targets, max_per_artist=1),
        "val": _sample_split(val_df, val_targets, max_per_artist=1),
        "train": _sample_split(train_df, train_targets, max_per_artist=max_per_artist_train),
    }


def _fetch_and_validate_one(
    cand: Dict[str, Any],
    shard_index: Dict[str, Any],
    out_dir: Path,
    max_edge: int,
    min_side: int,
    max_blockiness: float,
    min_hf_ratio: float,
) -> Tuple[Optional[Dict[str, Any]], str]:
    fname = f"{cand['id']}.png"
    meta = shard_index.get(fname)
    if meta is None:
        return None, "missing_in_shard_index"
    if meta["size"] > 25_000_000:
        return None, "too_large_bytes"

    tar_url = f"{REPO_BASE}/images/{cand['shard']:04d}.tar"
    try:
        raw, _ = _fetch_bytes(tar_url, meta["offset"], meta["offset"] + meta["size"] - 1)
    except Exception:
        return None, "fetch_error"

    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception:
        return None, "decode_error"

    if im.mode in ("1", "L", "LA"):
        return None, "grayscale_mode"

    if "A" in im.mode or im.mode == "P":
        rgba = im.convert("RGBA")
        alpha = np.asarray(rgba)[:, :, 3]
        if float((alpha < 255).mean()) > 0.002:
            return None, "transparent_alpha"
        rgb = np.asarray(rgba)[:, :, :3]
    else:
        rgb = np.asarray(im.convert("RGB"))

    orig_h, orig_w = rgb.shape[:2]
    if min(orig_h, orig_w) < min_side:
        return None, "too_small_decoded"

    # Reject near-monochrome / grayscale RGB images
    chroma = (rgb.max(axis=2).astype(np.float32) - rgb.min(axis=2).astype(np.float32)).mean()
    if chroma < 12.0:
        return None, "low_chroma"

    # Cap oversized 4K+ canvases cleanly with Lanczos-3 so HR is sharp at 1:1 pixel scale
    if max(orig_h, orig_w) > max_edge:
        scale = max_edge / float(max(orig_h, orig_w))
        new_w = max(2, int(round(orig_w * scale)) & ~1)
        new_h = max(2, int(round(orig_h * scale)) & ~1)
        rgb = np.asarray(Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.LANCZOS))
    else:
        new_h = orig_h - (orig_h % 2)
        new_w = orig_w - (orig_w % 2)
        rgb = rgb[:new_h, :new_w]

    gray = 0.299 * rgb[:, :, 0].astype(np.float32) + 0.587 * rgb[:, :, 1].astype(np.float32) + 0.114 * rgb[:, :, 2].astype(np.float32)
    blk = _blockiness_8x8(gray)
    if blk > max_blockiness:
        return None, "jpeg_blockiness"

    hf = _high_freq_ratio(gray)
    if hf < min_hf_ratio:
        return None, "soft_hr"

    # Reject mostly blank/flat images
    gx = float(np.abs(np.diff(gray[::4, ::4], axis=1)).mean())
    gy = float(np.abs(np.diff(gray[::4, ::4], axis=0)).mean())
    edge_weight = gx + gy
    if edge_weight < 2.0:
        return None, "too_flat"

    dhash = _dhash64(rgb)
    out_name = f"{cand['id']}.png"
    out_path = out_dir / out_name
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        return None, "encode_error"
    out_bytes = buf.tobytes()
    out_path.write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()

    entry = {
        "file": out_name,
        "id": cand["id"],
        "pixiv_id": cand["pixiv_id"],
        "artist": cand["artist"],
        "bucket": cand["bucket"],
        "score": cand["score"],
        "shard": cand["shard"],
        "orig_w": orig_w,
        "orig_h": orig_h,
        "w": int(rgb.shape[1]),
        "h": int(rgb.shape[0]),
        "blockiness": round(blk, 4),
        "hf_ratio": round(hf, 4),
        "edge_weight": round(edge_weight, 4),
        "sha256": sha,
        "dhash": f"{dhash:016x}",
    }
    return entry, "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for frames/ and manifests")
    parser.add_argument("--parquet-path", type=Path, default=None, help="Optional local metadata.parquet path")
    parser.add_argument("--num-shards", type=int, default=80, help="Number of Danbooru shards to sample (out of 1000)")
    parser.add_argument("--train-size", type=int, default=2400, help="Total target train PNGs (50/25/25 stratified)")
    parser.add_argument("--val-size", type=int, default=60, help="Total target dev val PNGs (equal across 3 buckets)")
    parser.add_argument("--holdout-size", type=int, default=150, help="Total target sealed holdout PNGs (equal across 3 buckets)")
    parser.add_argument("--min-side", type=int, default=1024)
    parser.add_argument("--max-edge", type=int, default=2048)
    parser.add_argument("--min-score", type=int, default=10)
    parser.add_argument("--max-blockiness", type=float, default=1.12)
    parser.add_argument("--min-hf-ratio", type=float, default=0.45)
    parser.add_argument("--max-per-artist-train", type=int, default=4)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    frames_dir = args.out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    train_targets = {
        "standard": int(round(args.train_size * 0.50)),
        "cel_flat": int(round(args.train_size * 0.25)),
        "painterly_scenic": args.train_size - int(round(args.train_size * 0.50)) - int(round(args.train_size * 0.25)),
    }
    val_each = args.val_size // 3
    val_targets = {"standard": val_each, "cel_flat": val_each, "painterly_scenic": args.val_size - 2 * val_each}
    hold_each = args.holdout_size // 3
    holdout_targets = {"standard": hold_each, "cel_flat": hold_each, "painterly_scenic": args.holdout_size - 2 * hold_each}

    df = load_candidate_metadata(args.parquet_path, args.num_shards, args.min_side, args.min_score, args.seed)
    planned = plan_artist_disjoint_candidates(
        df,
        train_targets=train_targets,
        val_targets=val_targets,
        holdout_targets=holdout_targets,
        max_per_artist_train=args.max_per_artist_train,
        oversample=1.45,
        seed=args.seed,
    )

    all_shards = sorted({c["shard"] for split in planned.values() for c in split})
    print(f"Fetching {len(all_shards)} shard index JSONs...", flush=True)
    shard_indices = fetch_shard_indices(all_shards, workers=args.workers)

    # Process holdout -> val -> train so sealed holdout gets priority on any near-duplicate collisions
    split_targets = {"holdout": holdout_targets, "val": val_targets, "train": train_targets}
    seen_sha: set[str] = set()
    seen_dhashes: List[int] = []
    final_splits: Dict[str, List[Dict[str, Any]]] = {}
    rejection_stats: Dict[str, Counter[str]] = {}

    for split_name in ("holdout", "val", "train"):
        targets = split_targets[split_name]
        cands = planned[split_name]
        accepted: List[Dict[str, Any]] = []
        bucket_counts: Counter[str] = Counter()
        rej: Counter[str] = Counter()

        print(f"\nBuilding split '{split_name}' (targets={targets}, candidates={len(cands)})...", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            # Process in waves so we stop as soon as all buckets hit their targets
            idx = 0
            wave_size = max(32, args.workers * 4)
            while idx < len(cands) and any(bucket_counts[b] < targets[b] for b in targets):
                wave = [
                    c for c in cands[idx : idx + wave_size]
                    if bucket_counts[c["bucket"]] < targets[c["bucket"]]
                ]
                idx += wave_size
                if not wave:
                    continue
                futs = [
                    ex.submit(
                        _fetch_and_validate_one,
                        c,
                        shard_indices[c["shard"]],
                        frames_dir,
                        args.max_edge,
                        args.min_side,
                        args.max_blockiness,
                        args.min_hf_ratio,
                    )
                    for c in wave
                ]
                for fut in as_completed(futs):
                    entry, status = fut.result()
                    if entry is None:
                        rej[status] += 1
                        continue
                    b = entry["bucket"]
                    if bucket_counts[b] >= targets[b]:
                        (frames_dir / entry["file"]).unlink(missing_ok=True)
                        continue
                    dh = int(entry["dhash"], 16)
                    if entry["sha256"] in seen_sha or any(_hamming64(dh, prev) <= 4 for prev in seen_dhashes):
                        (frames_dir / entry["file"]).unlink(missing_ok=True)
                        rej["near_duplicate"] += 1
                        continue
                    seen_sha.add(entry["sha256"])
                    seen_dhashes.append(dh)
                    accepted.append(entry)
                    bucket_counts[b] += 1

                if len(accepted) % 200 < wave_size or not any(bucket_counts[b] < targets[b] for b in targets):
                    print(
                        f"  [{split_name}] accepted={len(accepted)}/{sum(targets.values())} "
                        f"buckets={dict(bucket_counts)} rej={dict(rej.most_common(4))} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )

        final_splits[split_name] = sorted(accepted, key=lambda e: e["id"])
        rejection_stats[split_name] = rej
        manifest_path = args.out_dir / f"{split_name}-manifest.json"
        manifest_path.write_text(json.dumps(final_splits[split_name], indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {manifest_path} ({len(accepted)} entries)", flush=True)

    # Verify strict artist & SHA disjointness across splits
    split_artists = {k: {e["artist"] for e in v if e["artist"]} for k, v in final_splits.items()}
    split_shas = {k: {e["sha256"] for e in v} for k, v in final_splits.items()}
    assert split_artists["holdout"].isdisjoint(split_artists["val"])
    assert split_artists["holdout"].isdisjoint(split_artists["train"])
    assert split_artists["val"].isdisjoint(split_artists["train"])
    assert split_shas["holdout"].isdisjoint(split_shas["val"])
    assert split_shas["holdout"].isdisjoint(split_shas["train"])
    assert split_shas["val"].isdisjoint(split_shas["train"])

    summary = {
        "source": "deepghs/danbooru2024-sfw",
        "seed": args.seed,
        "num_shards": args.num_shards,
        "min_side": args.min_side,
        "max_edge": args.max_edge,
        "min_score": args.min_score,
        "max_blockiness": args.max_blockiness,
        "min_hf_ratio": args.min_hf_ratio,
        "elapsed_sec": round(time.time() - t0, 1),
        "splits": {
            k: {
                "count": len(v),
                "unique_artists": len(split_artists[k]),
                "pixiv_fraction": round(sum(1 for e in v if e["pixiv_id"] is not None) / max(len(v), 1), 4),
                "buckets": dict(Counter(e["bucket"] for e in v)),
                "rejections": dict(rejection_stats[k]),
            }
            for k, v in final_splits.items()
        },
        "disjointness_verified": True,
    }
    summary_path = args.out_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nDataset build complete in {summary['elapsed_sec']}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
