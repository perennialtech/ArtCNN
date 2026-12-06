# SPDX-FileCopyrightText: 2026 perennialtech contributors
# SPDX-License-Identifier: MIT

"""Mint powered artist-disjoint v3 dev (150) and sealed holdout (210) splits.

Preserves existing train/val/holdout manifests untouched and guarantees transitive
disjointness across artist tokens, IDs, MD5s, SHA-256 hashes, and perceptual dHash (<=6).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from build_danbooru_dataset import (
    CROSS_SPLIT_DHASH_MAX_HAMMING,
    _artist_tokens,
    _fetch_and_validate_one,
    _hamming64,
    _partition_artist_components,
    _sample_split,
    fetch_shard_indices,
    load_candidate_metadata,
    verify_split_disjointness,
)


REQUIRED_EXISTING_SPLITS = ("train", "val", "holdout")


def load_existing_manifests(data_dir: Path) -> Dict[str, List[dict]]:
    """Load required existing train/val/holdout manifests; fail closed if any is missing."""
    existing_splits: Dict[str, List[dict]] = {}
    missing: List[str] = []
    for name in REQUIRED_EXISTING_SPLITS:
        mp = data_dir / f"{name}-manifest.json"
        if not mp.is_file():
            missing.append(str(mp))
        else:
            existing_splits[name] = json.loads(mp.read_text(encoding="utf-8"))
    if missing:
        raise FileNotFoundError(
            f"Missing required existing manifest(s) in {data_dir}: {', '.join(missing)}"
        )
    return existing_splits


def partition_v3_artists(
    unique_artists: List[str],
    val_v3_size: int,
    holdout_v3_size: int,
    rng: np.random.Generator,
) -> Tuple[Set[str], Set[str]]:
    """Partition surviving artist components proportionally between holdout_v3 and val_v3."""
    comps = _partition_artist_components(unique_artists, rng)
    if len(comps) < 2:
        raise RuntimeError(
            f"Need at least 2 disjoint artist components to partition val_v3 and holdout_v3, got {len(comps)}"
        )
    total_target = max(val_v3_size + holdout_v3_size, 1)
    hold_frac = holdout_v3_size / float(total_target)
    split_pt = int(round(len(comps) * hold_frac))
    split_pt = max(1, min(len(comps) - 1, split_pt))
    hold_v3_artists: Set[str] = set().union(*comps[:split_pt])
    val_v3_artists: Set[str] = set().union(*comps[split_pt:])
    return hold_v3_artists, val_v3_artists


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--parquet-path", type=Path, default=None, help="Optional local metadata.parquet path")
    parser.add_argument("--val-v3-size", type=int, default=150, help="Powered dev split (50 per bucket)")
    parser.add_argument("--holdout-v3-size", type=int, default=210, help="Fresh sealed v3 holdout (70 per bucket)")
    parser.add_argument("--num-shards", type=int, default=400, help="Danbooru shards to sample for v3 eval splits")
    parser.add_argument("--min-side", type=int, default=1024)
    parser.add_argument("--max-edge", type=int, default=2048)
    parser.add_argument("--min-score", type=int, default=10)
    parser.add_argument("--max-blockiness", type=float, default=1.12)
    parser.add_argument("--min-hf-ratio", type=float, default=0.45)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    t0 = time.time()
    frames_dir = args.data_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    existing_splits = load_existing_manifests(args.data_dir)
    print(f"Loaded existing splits: { {k: len(v) for k, v in existing_splits.items()} }", flush=True)

    excl_ids: Set[int] = set()
    excl_md5s: Set[str] = set()
    excl_artists: Set[str] = set()
    seen_sha: Set[str] = set()
    seen_dhashes: List[int] = []
    for rows in existing_splits.values():
        for e in rows:
            if e.get("id") is not None:
                excl_ids.add(int(e["id"]))
            if e.get("md5"):
                excl_md5s.add(str(e["md5"]).lower())
            excl_artists.update(_artist_tokens(e.get("artist", "")))
            if e.get("sha256"):
                seen_sha.add(str(e["sha256"]).lower())
            if e.get("dhash"):
                seen_dhashes.append(int(str(e["dhash"]), 16))

    df = load_candidate_metadata(
        parquet_path=args.parquet_path,
        num_shards=args.num_shards,
        min_side=args.min_side,
        min_score=args.min_score,
        seed=args.seed,
    )
    # Filter to known artists completely disjoint from all existing splits
    known = df[df["artist"].astype(str).str.len() > 0].copy()
    mask = []
    for row in known.itertuples(index=False):
        if int(row.id) in excl_ids or str(row.md5 or "").lower() in excl_md5s:
            mask.append(False)
            continue
        toks = _artist_tokens(str(row.artist))
        mask.append(bool(toks) and toks.isdisjoint(excl_artists))
    known = known[mask].copy()

    rng = np.random.default_rng(args.seed)
    unique_artists = sorted(known["artist"].unique().tolist())
    hold_v3_artists, val_v3_artists = partition_v3_artists(
        unique_artists,
        val_v3_size=args.val_v3_size,
        holdout_v3_size=args.holdout_v3_size,
        rng=rng,
    )

    h_each = args.holdout_v3_size // 3
    hold_targets = {"standard": h_each, "cel_flat": h_each, "painterly_scenic": args.holdout_v3_size - 2 * h_each}
    v_each = args.val_v3_size // 3
    val_targets = {"standard": v_each, "cel_flat": v_each, "painterly_scenic": args.val_v3_size - 2 * v_each}

    planned = {
        "holdout_v3": _sample_split(
            known[known["artist"].isin(hold_v3_artists)],
            hold_targets,
            max_per_artist=1,
            rng=rng,
            oversample=3.0,
        ),
        "val_v3": _sample_split(
            known[known["artist"].isin(val_v3_artists)],
            val_targets,
            max_per_artist=1,
            rng=rng,
            oversample=3.0,
        ),
    }
    all_shards = sorted({c["shard"] for split in planned.values() for c in split})
    print(f"Fetching {len(all_shards)} shard indices for v3 eval splits...", flush=True)
    shard_indices = fetch_shard_indices(all_shards, workers=min(16, args.workers))

    new_splits: Dict[str, List[dict]] = {}
    targets_map = {"holdout_v3": hold_targets, "val_v3": val_targets}
    for split_name in ("holdout_v3", "val_v3"):
        cands = planned[split_name]
        targets = targets_map[split_name]
        accepted: List[dict] = []
        bucket_counts: Counter[str] = Counter()
        idx = 0
        wave_size = max(args.workers * 3, 24)
        print(f"Building {split_name} (targets={targets}, cands={len(cands)})...", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            while idx < len(cands) and any(bucket_counts[b] < targets[b] for b in targets):
                wave = []
                while idx < len(cands) and len(wave) < wave_size:
                    c = cands[idx]
                    idx += 1
                    if bucket_counts[c["bucket"]] < targets[c["bucket"]]:
                        wave.append(c)
                if not wave:
                    break
                futs = [
                    ex.submit(
                        _fetch_and_validate_one,
                        c,
                        shard_indices[c["shard"]],
                        frames_dir,
                        max_edge=args.max_edge,
                        min_side=args.min_side,
                        max_blockiness=args.max_blockiness,
                        min_hf_ratio=args.min_hf_ratio,
                    )
                    for c in wave
                ]
                for fut in futs:
                    entry, reason = fut.result()
                    if entry is None:
                        continue
                    b = entry["bucket"]
                    if bucket_counts[b] >= targets[b]:
                        (frames_dir / entry["file"]).unlink(missing_ok=True)
                        continue
                    sha = str(entry["sha256"]).lower()
                    dh = int(entry["dhash"], 16)
                    if sha in seen_sha or any(_hamming64(dh, prev) <= CROSS_SPLIT_DHASH_MAX_HAMMING for prev in seen_dhashes):
                        (frames_dir / entry["file"]).unlink(missing_ok=True)
                        continue
                    seen_sha.add(sha)
                    seen_dhashes.append(dh)
                    accepted.append(entry)
                    bucket_counts[b] += 1

        unmet = {b: (bucket_counts[b], targets[b]) for b in targets if bucket_counts[b] < targets[b]}
        if unmet:
            raise RuntimeError(
                f"Split '{split_name}' failed to meet bucket targets (got/target): {unmet}. "
                f"Increase --num-shards (current={args.num_shards})."
            )

        accepted = sorted(accepted, key=lambda e: int(e["id"]))
        new_splits[split_name] = accepted
        out_name = "holdout-v3-manifest.json" if split_name == "holdout_v3" else "val-v3-manifest.json"
        (args.data_dir / out_name).write_text(json.dumps(accepted, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_name}: {len(accepted)} entries ({dict(bucket_counts)})", flush=True)

    # Verify full 5-way all-pairs transitive disjointness across train, val, holdout, val_v3, holdout_v3
    all_splits = {**existing_splits, **new_splits}
    verify_split_disjointness(all_splits, dhash_max_hamming=CROSS_SPLIT_DHASH_MAX_HAMMING)
    print(f"Verified 5-way transitive disjointness across all splits in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
