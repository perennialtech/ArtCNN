# SPDX-FileCopyrightText: 2026 perennialtech contributors
# SPDX-License-Identifier: MIT

"""Build an artist-disjoint, style-stratified lossless PNG dataset from deepghs/danbooru2024-sfw.

Streams metadata.parquet (or reads a local copy), filters for clean high-resolution
original PNG anime illustrations, fetches exact byte ranges from images/XXXX.tar
using images/XXXX.json indices, enforces pixel-level quality gates (alpha, chroma,
8x8 JPEG blockiness, high-frequency sharpness, clean Lanczos-3 cap at 2048px),
optionally preserves frozen val/holdout manifests verbatim, and verifies transitive
artist, ID, MD5, SHA-256, and perceptual dHash disjointness across train/val/holdout.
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
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "CROSS_SPLIT_DHASH_MAX_HAMMING",
    "_artist_tokens",
    "_fetch_and_validate_one",
    "_hamming64",
    "_partition_artist_components",
    "_sample_split",
    "fetch_shard_indices",
    "load_candidate_metadata",
    "plan_artist_disjoint_candidates",
    "verify_split_disjointness",
]

REPO_BASE = "https://huggingface.co/datasets/deepghs/danbooru2024-sfw/resolve/main"
USER_AGENT = "ArtCNN-Dataset-Builder/1.0"
CROSS_SPLIT_DHASH_MAX_HAMMING = 6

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


def _artist_tokens(artist_str: str) -> Set[str]:
    return {tok.strip().lower() for tok in str(artist_str or "").split() if tok.strip()}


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
    extra_shards: Optional[Set[int]] = None,
) -> pd.DataFrame:
    import pandas as pd
    import pyarrow.parquet as pq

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
    if extra_shards:
        chosen_shards |= {int(s) for s in extra_shards}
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


def _filter_excluded_candidates(
    df: pd.DataFrame,
    excluded_ids: Set[int],
    excluded_md5s: Set[str],
    excluded_artist_tokens: Set[str],
) -> pd.DataFrame:
    """Drop all rows matching any kept val/holdout ID, MD5, or transitive artist token."""
    import pandas as pd

    if df.empty:
        return df
    # Expand excluded MD5s and artist tokens transitively from matching rows in df
    all_excl_ids = set(excluded_ids)
    all_excl_md5s = {m.lower() for m in excluded_md5s if m}
    all_excl_tokens = {t.lower() for t in excluded_artist_tokens if t}

    if all_excl_ids:
        matched_by_id = df[df["id"].isin(all_excl_ids)]
        for m in matched_by_id["md5"].dropna().astype(str):
            all_excl_md5s.add(m.lower())
        for a in matched_by_id["artist"].dropna().astype(str):
            all_excl_tokens |= _artist_tokens(a)

    mask = pd.Series(True, index=df.index)
    if all_excl_ids:
        mask &= ~df["id"].isin(all_excl_ids)
    if all_excl_md5s:
        mask &= ~df["md5"].fillna("").astype(str).str.lower().isin(all_excl_md5s)
    if all_excl_tokens:
        # Reject any row if ANY of its space-separated artist tokens is in all_excl_tokens
        has_overlap = df["artist"].fillna("").map(lambda a: bool(_artist_tokens(a) & all_excl_tokens))
        mask &= ~has_overlap
    return df[mask].copy()


def _partition_artist_components(artists: List[str], rng: np.random.Generator) -> List[Set[str]]:
    """Group multi-artist strings into connected components by shared artist tokens."""
    token_to_idx: Dict[str, int] = {}
    parent = list(range(len(artists)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i, a in enumerate(artists):
        for tok in _artist_tokens(a):
            if tok in token_to_idx:
                union(i, token_to_idx[tok])
            else:
                token_to_idx[tok] = i

    comp_map: Dict[int, Set[str]] = {}
    for i, a in enumerate(artists):
        comp_map.setdefault(find(i), set()).add(a)
    comps = list(comp_map.values())
    order = rng.permutation(len(comps))
    return [comps[int(i)] for i in order]



def _optional_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _sample_split(
    sub: Any,
    targets: Dict[str, int],
    max_per_artist: int,
    rng: np.random.Generator,
    oversample: float = 2.2,
) -> List[Dict[str, Any]]:
    """Sample oversampled candidate rows per bucket while enforcing max_per_artist across the entire split."""
    chosen: List[Dict[str, Any]] = []
    used_ids: Set[int] = set()
    artist_counts: Counter[str] = Counter()
    is_df = hasattr(sub, "itertuples")

    for bucket, target in targets.items():
        if target <= 0:
            continue
        bucket_oversample = max(oversample, 2.6) if bucket == "cel_flat" else oversample
        need = int(math.ceil(target * bucket_oversample))
        if is_df:
            bdf = sub[sub["bucket"] == bucket].copy()
            bdf = bdf.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1)))
            rows_iter = (
                {
                    "id": row.id,
                    "shard": row.shard,
                    "bucket": row.bucket,
                    "artist": row.artist,
                    "pixiv_id": row.pixiv_id,
                    "score": row.score,
                    "md5": row.md5,
                }
                for row in bdf.itertuples(index=False)
            )
        else:
            bucket_rows = [r for r in sub if r["bucket"] == bucket]
            order = rng.permutation(len(bucket_rows))
            rows_iter = (bucket_rows[int(i)] for i in order)

        picked = 0
        for row in rows_iter:
            row_id = int(row["id"])
            if row_id in used_ids:
                continue
            artist_str = str(row.get("artist") or "")
            toks = _artist_tokens(artist_str)
            if toks and any(artist_counts[tok] >= max_per_artist for tok in toks):
                continue
            used_ids.add(row_id)
            for tok in toks:
                artist_counts[tok] += 1
            chosen.append(
                {
                    "id": row_id,
                    "shard": int(row["shard"]),
                    "bucket": str(row["bucket"]),
                    "artist": artist_str,
                    "pixiv_id": _optional_int(row.get("pixiv_id")),
                    "score": int(row["score"]),
                    "md5": str(row.get("md5") or "").lower(),
                }
            )
            picked += 1
            if picked >= need:
                break
    return chosen

def plan_artist_disjoint_candidates(
    df: pd.DataFrame,
    train_targets: Dict[str, int],
    val_targets: Dict[str, int],
    holdout_targets: Dict[str, int],
    max_per_artist_train: int,
    oversample: float,
    seed: int,
    excluded_ids: Optional[Set[int]] = None,
    excluded_md5s: Optional[Set[str]] = None,
    excluded_artist_tokens: Optional[Set[str]] = None,
    skip_splits: Optional[Set[str]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    skip = set(skip_splits or ())

    filtered = _filter_excluded_candidates(
        df,
        excluded_ids=excluded_ids or set(),
        excluded_md5s=excluded_md5s or set(),
        excluded_artist_tokens=excluded_artist_tokens or set(),
    )

    known = filtered[filtered["artist"] != ""].copy()
    unique_artists = list(known["artist"].unique())
    comps = _partition_artist_components(unique_artists, rng)

    n_comps = len(comps)
    n_hold_comp = 0 if "holdout" in skip else max(400, int(n_comps * 0.15))
    n_val_comp = 0 if "val" in skip else max(200, int(n_comps * 0.08))

    hold_artists: Set[str] = set().union(*comps[:n_hold_comp]) if n_hold_comp > 0 else set()
    val_artists: Set[str] = set().union(*comps[n_hold_comp : n_hold_comp + n_val_comp]) if n_val_comp > 0 else set()
    train_artists: Set[str] = set().union(*comps[n_hold_comp + n_val_comp :]) if (n_hold_comp + n_val_comp) < n_comps else set()

    assert hold_artists.isdisjoint(val_artists)
    assert hold_artists.isdisjoint(train_artists)
    assert val_artists.isdisjoint(train_artists)

    out: Dict[str, List[Dict[str, Any]]] = {"holdout": [], "val": [], "train": []}
    if "holdout" not in skip:
        hold_df = known[known["artist"].isin(hold_artists)]
        out["holdout"] = _sample_split(hold_df, holdout_targets, max_per_artist=1, rng=rng, oversample=oversample)
    if "val" not in skip:
        val_df = known[known["artist"].isin(val_artists)]
        out["val"] = _sample_split(val_df, val_targets, max_per_artist=1, rng=rng, oversample=oversample)
    if "train" not in skip:
        train_df = filtered[(filtered["artist"].isin(train_artists)) | (filtered["artist"] == "")]
        out["train"] = _sample_split(
            train_df, train_targets, max_per_artist=max_per_artist_train, rng=rng, oversample=oversample
        )
    return out


def _materialize_kept_entry(
    entry: Dict[str, Any],
    shard_index: Dict[str, Any],
    out_dir: Path,
    max_edge: int,
) -> Tuple[Dict[str, Any], str]:
    """Ensure an existing frozen val/holdout entry is materialized in out_dir/frames/."""
    out_path = out_dir / entry["file"]
    expected_sha = entry.get("sha256")
    if out_path.is_file():
        if expected_sha:
            actual_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
            if actual_sha == expected_sha:
                return entry, "cached"
        else:
            return entry, "cached"

    fname = f"{entry['id']}.png"
    meta = shard_index.get(fname)
    if meta is None:
        raise RuntimeError(f"Frozen manifest item {fname} missing in shard {entry['shard']:04d} index")

    tar_url = f"{REPO_BASE}/images/{int(entry['shard']):04d}.tar"
    raw, _ = _fetch_bytes(tar_url, meta["offset"], meta["offset"] + meta["size"] - 1)
    im = Image.open(io.BytesIO(raw))
    im.load()
    if "A" in im.mode or im.mode == "P":
        rgb = np.asarray(im.convert("RGBA"))[:, :, :3]
    else:
        rgb = np.asarray(im.convert("RGB"))

    orig_h, orig_w = rgb.shape[:2]
    target_w = int(entry.get("w", orig_w - (orig_w % 2)))
    target_h = int(entry.get("h", orig_h - (orig_h % 2)))
    if max(orig_h, orig_w) > max_edge or (orig_w < target_w or orig_h < target_h):
        rgb = np.asarray(Image.fromarray(rgb).resize((target_w, target_h), Image.Resampling.LANCZOS))
    elif (orig_w, orig_h) != (target_w, target_h):
        if orig_w - target_w <= 1 and orig_h - target_h <= 1:
            rgb = rgb[:target_h, :target_w]
        else:
            rgb = np.asarray(Image.fromarray(rgb).resize((target_w, target_h), Image.Resampling.LANCZOS))

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError(f"Failed to encode frozen manifest item {fname}")
    out_bytes = buf.tobytes()
    out_path.write_bytes(out_bytes)

    if entry.get("dhash"):
        dh_actual = _dhash64(rgb)
        dh_expected = int(entry["dhash"], 16)
        if _hamming64(dh_actual, dh_expected) > 1:
            raise RuntimeError(
                f"Materialized frozen item {fname} dHash mismatch: actual={dh_actual:016x} expected={dh_expected:016x}"
            )
    return entry, "fetched"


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
        "md5": cand.get("md5", ""),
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


def verify_split_disjointness(
    final_splits: Dict[str, List[Dict[str, Any]]],
    dhash_max_hamming: int = CROSS_SPLIT_DHASH_MAX_HAMMING,
) -> Dict[str, Any]:
    """Fail-closed transitive verification of ID, artist token, MD5, SHA-256, and dHash disjointness."""
    keys = sorted(final_splits.keys())
    pairs = [(keys[i], keys[j]) for i in range(len(keys)) for j in range(i + 1, len(keys))]
    split_ids = {k: {int(e["id"]) for e in v if e.get("id") is not None} for k, v in final_splits.items()}
    split_md5s = {k: {str(e["md5"]).lower() for e in v if e.get("md5")} for k, v in final_splits.items()}
    split_shas = {k: {str(e["sha256"]).lower() for e in v if e.get("sha256")} for k, v in final_splits.items()}
    split_artist_tokens = {
        k: {tok for e in v for tok in _artist_tokens(e.get("artist", ""))}
        for k, v in final_splits.items()
    }
    split_dhashes = {
        k: [(int(e["id"]), int(e["dhash"], 16)) for e in v if e.get("dhash")]
        for k, v in final_splits.items()
    }

    min_cross_hamming = 64
    for s1, s2 in pairs:
        id_ov = split_ids[s1] & split_ids[s2]
        if id_ov:
            raise RuntimeError(f"Split ID collision between {s1} and {s2}: {sorted(id_ov)[:5]}")
        art_ov = split_artist_tokens[s1] & split_artist_tokens[s2]
        if art_ov:
            raise RuntimeError(f"Transitive artist collision between {s1} and {s2}: {sorted(art_ov)[:5]}")
        md5_ov = split_md5s[s1] & split_md5s[s2]
        if md5_ov:
            raise RuntimeError(f"Split MD5 collision between {s1} and {s2}: {sorted(md5_ov)[:5]}")
        sha_ov = split_shas[s1] & split_shas[s2]
        if sha_ov:
            raise RuntimeError(f"Split SHA-256 collision between {s1} and {s2}: {sorted(sha_ov)[:5]}")

        # Check all cross-split perceptual dHash pairs against dhash_max_hamming
        d2_list = split_dhashes[s2]
        for id1, dh1 in split_dhashes[s1]:
            for id2, dh2 in d2_list:
                dist = _hamming64(dh1, dh2)
                if dist < min_cross_hamming:
                    min_cross_hamming = dist
                if dist <= dhash_max_hamming:
                    raise RuntimeError(
                        f"Cross-split dHash collision between {s1}:{id1} and {s2}:{id2} "
                        f"(hamming={dist} <= {dhash_max_hamming})"
                    )

    return {
        "disjointness_verified": True,
        "dhash_max_hamming_excluded": dhash_max_hamming,
        "min_cross_split_dhash_hamming": int(min_cross_hamming),
    }


def _compute_train_targets(train_size: int, cel_fraction: float) -> Dict[str, int]:
    if not (0.0 < cel_fraction < 1.0):
        raise ValueError(f"--cel-fraction must be in (0, 1), got {cel_fraction}")
    if cel_fraction <= 0.35:
        scenic_frac = cel_fraction
    else:
        scenic_frac = (1.0 - cel_fraction) * 0.40
    cel_n = int(round(train_size * cel_fraction))
    scenic_n = int(round(train_size * scenic_frac))
    std_n = max(0, train_size - cel_n - scenic_n)
    return {"standard": std_n, "cel_flat": cel_n, "painterly_scenic": scenic_n}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for frames/ and manifests")
    parser.add_argument("--parquet-path", type=Path, default=None, help="Optional local metadata.parquet path")
    parser.add_argument("--num-shards", type=int, default=80, help="Number of Danbooru shards to sample (out of 1000)")
    parser.add_argument("--train-size", type=int, default=2400, help="Total target train PNGs")
    parser.add_argument("--val-size", type=int, default=60, help="Total target dev val PNGs (ignored if --keep-val-manifest)")
    parser.add_argument("--holdout-size", type=int, default=150, help="Total target sealed holdout PNGs (ignored if --keep-holdout-manifest)")
    parser.add_argument("--keep-val-manifest", type=Path, default=None, help="Preserve exact existing val manifest and materialize its frames")
    parser.add_argument("--keep-holdout-manifest", type=Path, default=None, help="Preserve exact existing holdout manifest and materialize its frames")
    parser.add_argument("--cel-fraction", type=float, default=None, help="Fraction of train split allocated to cel_flat (default 0.30 when expanding, else 0.25)")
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

    kept_manifests: Dict[str, List[Dict[str, Any]]] = {}
    if args.keep_holdout_manifest is not None:
        kept_manifests["holdout"] = json.loads(args.keep_holdout_manifest.read_text(encoding="utf-8"))
        print(f"Loaded frozen holdout manifest ({len(kept_manifests['holdout'])} items): {args.keep_holdout_manifest}", flush=True)
    if args.keep_val_manifest is not None:
        kept_manifests["val"] = json.loads(args.keep_val_manifest.read_text(encoding="utf-8"))
        print(f"Loaded frozen val manifest ({len(kept_manifests['val'])} items): {args.keep_val_manifest}", flush=True)

    expanding = bool(kept_manifests)
    cel_fraction = args.cel_fraction if args.cel_fraction is not None else (0.30 if expanding else 0.25)
    train_targets = _compute_train_targets(args.train_size, cel_fraction)
    val_each = args.val_size // 3
    val_targets = {"standard": val_each, "cel_flat": val_each, "painterly_scenic": args.val_size - 2 * val_each}
    hold_each = args.holdout_size // 3
    holdout_targets = {"standard": hold_each, "cel_flat": hold_each, "painterly_scenic": args.holdout_size - 2 * hold_each}
    print(f"Train targets (cel_fraction={cel_fraction:.2f}): {train_targets}", flush=True)

    excluded_ids: Set[int] = set()
    excluded_md5s: Set[str] = set()
    excluded_artist_tokens: Set[str] = set()
    kept_shards: Set[int] = set()
    for entries in kept_manifests.values():
        for e in entries:
            if e.get("id") is not None:
                excluded_ids.add(int(e["id"]))
            if e.get("md5"):
                excluded_md5s.add(str(e["md5"]).lower())
            if e.get("artist"):
                excluded_artist_tokens |= _artist_tokens(e["artist"])
            if e.get("shard") is not None:
                kept_shards.add(int(e["shard"]))

    df = load_candidate_metadata(
        args.parquet_path,
        args.num_shards,
        args.min_side,
        args.min_score,
        args.seed,
        extra_shards=kept_shards if kept_shards else None,
    )
    planned = plan_artist_disjoint_candidates(
        df,
        train_targets=train_targets,
        val_targets=val_targets,
        holdout_targets=holdout_targets,
        max_per_artist_train=args.max_per_artist_train,
        oversample=1.55,
        seed=args.seed,
        excluded_ids=excluded_ids,
        excluded_md5s=excluded_md5s,
        excluded_artist_tokens=excluded_artist_tokens,
        skip_splits=set(kept_manifests.keys()),
    )

    all_shards = sorted(
        {c["shard"] for split in planned.values() for c in split}
        | kept_shards
    )
    print(f"Fetching {len(all_shards)} shard index JSONs...", flush=True)
    shard_indices = fetch_shard_indices(all_shards, workers=args.workers)

    split_targets = {"holdout": holdout_targets, "val": val_targets, "train": train_targets}
    seen_sha: Set[str] = set()
    protected_dhashes: List[int] = []  # holdout + val dHashes enforced at Hamming <= 6
    seen_dhashes: List[int] = []       # all accepted dHashes enforced at Hamming <= 4 within-split
    final_splits: Dict[str, List[Dict[str, Any]]] = {}
    rejection_stats: Dict[str, Counter[str]] = {}

    # Process holdout -> val -> train so sealed holdout & val always get priority
    for split_name in ("holdout", "val", "train"):
        if split_name in kept_manifests:
            entries = kept_manifests[split_name]
            print(f"\nMaterializing frozen split '{split_name}' ({len(entries)} items)...", flush=True)
            status_counts: Counter[str] = Counter()
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [
                    ex.submit(_materialize_kept_entry, e, shard_indices[int(e["shard"])], frames_dir, args.max_edge)
                    for e in entries
                ]
                for fut in as_completed(futs):
                    _, st = fut.result()
                    status_counts[st] += 1
            for e in entries:
                if e.get("sha256"):
                    seen_sha.add(str(e["sha256"]))
                if e.get("dhash"):
                    dh = int(e["dhash"], 16)
                    protected_dhashes.append(dh)
                    seen_dhashes.append(dh)
            final_splits[split_name] = entries
            rejection_stats[split_name] = Counter()
            manifest_path = args.out_dir / f"{split_name}-manifest.json"
            manifest_path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
            print(f"Preserved {manifest_path} ({len(entries)} entries, status={dict(status_counts)})", flush=True)
            continue

        targets = split_targets[split_name]
        cands = planned[split_name]
        accepted: List[Dict[str, Any]] = []
        bucket_counts: Counter[str] = Counter()
        rej: Counter[str] = Counter()

        print(f"\nBuilding split '{split_name}' (targets={targets}, candidates={len(cands)})...", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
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
                    cross_dup = any(_hamming64(dh, p) <= CROSS_SPLIT_DHASH_MAX_HAMMING for p in protected_dhashes)
                    intra_dup = any(_hamming64(dh, prev) <= 4 for prev in seen_dhashes)
                    if entry["sha256"] in seen_sha or cross_dup or intra_dup:
                        (frames_dir / entry["file"]).unlink(missing_ok=True)
                        rej["cross_split_near_duplicate" if cross_dup else "near_duplicate"] += 1
                        continue
                    seen_sha.add(entry["sha256"])
                    seen_dhashes.append(dh)
                    if split_name in ("holdout", "val"):
                        protected_dhashes.append(dh)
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

    # Fail-closed transitive disjointness check across all splits
    disjoint_info = verify_split_disjointness(final_splits, dhash_max_hamming=CROSS_SPLIT_DHASH_MAX_HAMMING)
    split_artists = {k: {e["artist"] for e in v if e.get("artist")} for k, v in final_splits.items()}

    summary = {
        "source": "deepghs/danbooru2024-sfw",
        "seed": args.seed,
        "num_shards": args.num_shards,
        "cel_fraction": cel_fraction,
        "kept_manifests": sorted(kept_manifests.keys()),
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
                "pixiv_fraction": round(sum(1 for e in v if e.get("pixiv_id") is not None) / max(len(v), 1), 4),
                "buckets": dict(Counter(e["bucket"] for e in v)),
                "rejections": dict(rejection_stats[k]),
            }
            for k, v in final_splits.items()
        },
        **disjoint_info,
    }
    summary_path = args.out_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nDataset build complete in {summary['elapsed_sec']}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
