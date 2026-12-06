# SPDX-FileCopyrightText: 2026 perennialtech contributors
# SPDX-License-Identifier: MIT

"""Unit tests for dataset split disjointness, powered v3 split minter, Pareto eval harness, and CI-aware guardrails."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

import build_danbooru_dataset as bdd
import eval_pareto
import mint_powered_splits
import train_clean_stills
from models import ArtCNNRGB, ArtCNNRGBConfig


def _entry(
    eid: int,
    *,
    artist: str = "",
    bucket: str = "standard",
    md5: str = "",
    sha256: str = "",
    dhash: str = "0000000000000000",
    shard: int = 0,
) -> dict:
    return {
        "file": f"{eid}.png",
        "id": eid,
        "artist": artist or f"artist_{eid}",
        "bucket": bucket,
        "md5": md5 or f"{eid:032x}",
        "sha256": sha256 or f"{eid:064x}",
        "dhash": dhash,
        "shard": shard,
    }


def _distinct_dhash(index: int) -> str:
    """Return deterministic 64-bit hex dHashes with pairwise Hamming distance >= 16."""
    patterns = [
        0x0000000000000000,
        0xFFFF000000000000,
        0x0000FFFF00000000,
        0x00000000FFFF0000,
        0x000000000000FFFF,
        0xFFFFFFFF00000000,
        0x0000FFFFFFFF0000,
        0x00000000FFFFFFFF,
        0xFFFF0000FFFF0000,
        0x0000FFFF0000FFFF,
        0xAAAAAAAAAAAAAAAA,
        0x5555555555555555,
    ]
    return f"{patterns[index % len(patterns)]:016x}"


class TestDatasetSplitsAndMinter(unittest.TestCase):
    def test_sample_split_enforces_max_per_artist_across_buckets(self) -> None:
        # Same artist (and a collaborating artist token) appear across all 3 buckets
        rows = [
            {"id": 1, "shard": 1, "bucket": "standard", "artist": "alice", "pixiv_id": 10, "score": 20, "md5": "A" * 32},
            {"id": 2, "shard": 1, "bucket": "cel_flat", "artist": "alice", "pixiv_id": 11, "score": 20, "md5": "B" * 32},
            {"id": 3, "shard": 1, "bucket": "painterly_scenic", "artist": "alice bob", "pixiv_id": 12, "score": 20, "md5": "C" * 32},
            {"id": 4, "shard": 1, "bucket": "cel_flat", "artist": "carol", "pixiv_id": 13, "score": 20, "md5": "D" * 32},
            {"id": 5, "shard": 1, "bucket": "painterly_scenic", "artist": "dave", "pixiv_id": 14, "score": 20, "md5": "E" * 32},
        ]
        rng = np.random.default_rng(7)
        picked = bdd._sample_split(
            rows,
            {"standard": 1, "cel_flat": 1, "painterly_scenic": 1},
            max_per_artist=1,
            rng=rng,
            oversample=1.0,
        )
        seen_tokens: set[str] = set()
        for item in picked:
            toks = bdd._artist_tokens(item["artist"])
            self.assertTrue(toks.isdisjoint(seen_tokens), f"Duplicate artist token across buckets: {toks & seen_tokens}")
            seen_tokens |= toks
        # alice should appear at most once total across all buckets
        alice_count = sum(1 for item in picked if "alice" in bdd._artist_tokens(item["artist"]))
        self.assertEqual(alice_count, 1)
        # MD5s should be normalized to lowercase
        self.assertTrue(all(item["md5"] == item["md5"].lower() for item in picked))

    def test_verify_split_disjointness_all_pairs_five_splits(self) -> None:
        base = {
            "train": [_entry(1, artist="art_t", dhash=_distinct_dhash(0))],
            "val": [_entry(2, artist="art_v", dhash=_distinct_dhash(1))],
            "holdout": [_entry(3, artist="art_h", dhash=_distinct_dhash(2))],
            "val_v3": [_entry(4, artist="art_v3", dhash=_distinct_dhash(3))],
            "holdout_v3": [_entry(5, artist="art_h3", dhash=_distinct_dhash(4))],
        }
        info = bdd.verify_split_disjointness(base)
        self.assertTrue(info["disjointness_verified"])
        self.assertGreater(info["min_cross_split_dhash_hamming"], 6)

        # 1. Artist token collision between val_v3 and holdout_v3 (multi-artist collab)
        bad_artist = {k: [dict(x) for x in v] for k, v in base.items()}
        bad_artist["val_v3"][0]["artist"] = "art_v3 shared_collab"
        bad_artist["holdout_v3"][0]["artist"] = "shared_collab art_h3"
        with self.assertRaisesRegex(RuntimeError, "Transitive artist collision"):
            bdd.verify_split_disjointness(bad_artist)

        # 2. ID collision between train and val_v3
        bad_id = {k: [dict(x) for x in v] for k, v in base.items()}
        bad_id["val_v3"][0]["id"] = 1
        with self.assertRaisesRegex(RuntimeError, "Split ID collision"):
            bdd.verify_split_disjointness(bad_id)

        # 3. Case-insensitive MD5 collision between val_v3 and holdout_v3
        bad_md5 = {k: [dict(x) for x in v] for k, v in base.items()}
        bad_md5["val_v3"][0]["md5"] = "deadbeef" * 4
        bad_md5["holdout_v3"][0]["md5"] = "DEADBEEF" * 4
        with self.assertRaisesRegex(RuntimeError, "Split MD5 collision"):
            bdd.verify_split_disjointness(bad_md5)

        # 4. SHA-256 collision between train and val_v3
        bad_sha = {k: [dict(x) for x in v] for k, v in base.items()}
        bad_sha["val_v3"][0]["sha256"] = bad_sha["train"][0]["sha256"].upper()
        with self.assertRaisesRegex(RuntimeError, "Split SHA-256 collision"):
            bdd.verify_split_disjointness(bad_sha)

        # 5. Perceptual dHash <= 6 collision between val_v3 and holdout_v3
        bad_dh = {k: [dict(x) for x in v] for k, v in base.items()}
        dh_v3 = int(bad_dh["val_v3"][0]["dhash"], 16)
        bad_dh["holdout_v3"][0]["dhash"] = f"{dh_v3 ^ 0x3F:016x}"  # Hamming distance = 6
        with self.assertRaisesRegex(RuntimeError, "Cross-split dHash collision"):
            bdd.verify_split_disjointness(bad_dh)

        # Hamming distance = 7 should pass
        ok_dh = {k: [dict(x) for x in v] for k, v in base.items()}
        ok_dh["holdout_v3"][0]["dhash"] = f"{dh_v3 ^ 0x7F:016x}"  # Hamming distance = 7
        info_ok = bdd.verify_split_disjointness(ok_dh)
        self.assertEqual(info_ok["min_cross_split_dhash_hamming"], 7)

    def test_mint_powered_splits_missing_manifest_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            (data_dir / "train-manifest.json").write_text("[]", encoding="utf-8")
            (data_dir / "val-manifest.json").write_text("[]", encoding="utf-8")
            # holdout-manifest.json intentionally missing
            with self.assertRaises(FileNotFoundError):
                mint_powered_splits.load_existing_manifests(data_dir)

    def test_mint_powered_splits_partition_preserves_artist_components(self) -> None:
        artists = [
            "a1 a2",
            "a2 a3",
            "b1",
            "c1",
            "d1",
            "e1",
            "f1",
            "g1",
            "h1",
            "i1",
        ]
        hold_a, val_a = mint_powered_splits.partition_v3_artists(
            artists,
            val_v3_size=150,
            holdout_v3_size=210,
            rng=np.random.default_rng(123),
        )
        hold_toks = {t for a in hold_a for t in bdd._artist_tokens(a)}
        val_toks = {t for a in val_a for t in bdd._artist_tokens(a)}
        self.assertTrue(hold_toks.isdisjoint(val_toks))
        # Component {a1 a2, a2 a3} must stay together on one side
        self.assertEqual(("a1 a2" in hold_a), ("a2 a3" in hold_a))

    def test_mint_powered_splits_kwargs_and_unmet_target_fail_closed(self) -> None:
        class _FakeCol:
            def __init__(self, values: list):
                self._values = values

            def astype(self, _t):
                return self

            @property
            def str(self):
                return self

            def len(self):
                return _FakeMask([len(str(v)) for v in self._values])

            def unique(self):
                return np.array(sorted(set(self._values)))

            def isin(self, allowed: set):
                return [v in allowed for v in self._values]

            def __eq__(self, other):
                return [v == other for v in self._values]

        class _FakeMask:
            def __init__(self, vals: list):
                self._vals = vals

            def __gt__(self, other: int):
                return [v > other for v in self._vals]

        class _FakeRow:
            def __init__(self, d: dict):
                self.__dict__.update(d)

        class _FakeDF:
            def __init__(self, rows: list[dict]):
                self._rows = rows

            def __getitem__(self, key):
                if isinstance(key, str):
                    return _FakeCol([r[key] for r in self._rows])
                if isinstance(key, list):
                    return _FakeDF([r for r, keep in zip(self._rows, key) if keep])
                raise TypeError(key)

            def copy(self):
                return _FakeDF([dict(r) for r in self._rows])

            def itertuples(self, index: bool = False):
                return (_FakeRow(r) for r in self._rows)

            def sample(self, frac: float = 1.0, random_state: int = 0):
                rng = np.random.default_rng(random_state)
                order = rng.permutation(len(self._rows))
                return _FakeDF([self._rows[int(i)] for i in order])

        # Build enough candidates for 3-frame holdout_v3 & 3-frame val_v3
        cand_rows = []
        buckets = ["standard", "cel_flat", "painterly_scenic"]
        for i in range(12):
            cand_rows.append(
                {
                    "id": 100 + i,
                    "shard": i % 2,
                    "bucket": buckets[i % 3],
                    "artist": f"new_artist_{i}",
                    "pixiv_id": 1000 + i,
                    "score": 50,
                    "md5": f"{100 + i:032x}",
                }
            )

        observed_kwargs: list[dict] = []

        def _fake_fetch(cand, shard_index, out_dir, **kwargs):
            observed_kwargs.append(kwargs)
            eid = cand["id"]
            p = out_dir / f"{eid}.png"
            p.write_bytes(b"fake")
            return (
                {
                    "file": f"{eid}.png",
                    "id": eid,
                    "artist": cand["artist"],
                    "bucket": cand["bucket"],
                    "md5": cand["md5"],
                    "sha256": f"{eid:064x}",
                    "dhash": _distinct_dhash(eid % 12),
                    "shard": cand["shard"],
                },
                "ok",
            )

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            (data_dir / "train-manifest.json").write_text(json.dumps([_entry(1, dhash=_distinct_dhash(10))]), encoding="utf-8")
            (data_dir / "val-manifest.json").write_text(json.dumps([_entry(2, dhash=_distinct_dhash(11))]), encoding="utf-8")
            (data_dir / "holdout-manifest.json").write_text(json.dumps([]), encoding="utf-8")

            with (
                mock.patch.object(mint_powered_splits, "load_candidate_metadata", return_value=_FakeDF(cand_rows)),
                mock.patch.object(mint_powered_splits, "fetch_shard_indices", return_value={0: {}, 1: {}}),
                mock.patch.object(mint_powered_splits, "_fetch_and_validate_one", side_effect=_fake_fetch),
            ):
                # Expect unmet target RuntimeError when requesting 30 frames from only 12 candidates
                with self.assertRaisesRegex(RuntimeError, "failed to meet bucket targets"):
                    mint_powered_splits.main(
                        [
                            "--data-dir",
                            str(data_dir),
                            "--val-v3-size",
                            "30",
                            "--holdout-v3-size",
                            "30",
                            "--min-side",
                            "900",
                            "--max-edge",
                            "1800",
                            "--workers",
                            "2",
                        ]
                    )

            self.assertTrue(len(observed_kwargs) > 0)
            for kw in observed_kwargs:
                self.assertEqual(kw["max_edge"], 1800)
                self.assertEqual(kw["min_side"], 900)


class TestEvalParetoAndGuardrails(unittest.TestCase):
    def test_missing_frame_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            frames_dir = root / "frames"
            frames_dir.mkdir()
            manifest = root / "holdout.json"
            manifest.write_text(json.dumps([{"file": "missing.png", "bucket": "standard"}]), encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                eval_pareto._load_eval_entries(manifest, frames_dir)

    def test_non_finite_prediction_fails_closed(self) -> None:
        class _NaNModel(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = torch.zeros(x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3] * 2, device=x.device)
                out[0, 0, 0, 0] = float("nan")
                return out

        img = np.full((32, 32, 3), 128, dtype=np.uint8)
        with self.assertRaisesRegex(RuntimeError, "Non-finite prediction"):
            eval_pareto.eval_model(
                _NaNModel(),  # type: ignore[arg-type]
                [(img, "standard")],
                torch.device("cpu"),
                lpips_fn=None,
                dists_fn=None,
                scale=2,
            )

    def test_artist_clusters_connected_components(self) -> None:
        entries = [
            {"file": "1.png", "artist": "alice bob"},
            {"file": "2.png", "artist": "bob carol"},
            {"file": "3.png", "artist": "dave"},
            {"file": "4.png", "artist": ""},
            {"file": "5.png", "artist": ""},
        ]
        clusters = eval_pareto._build_artist_clusters(entries)
        self.assertEqual(clusters[0], clusters[1])
        self.assertNotEqual(clusters[0], clusters[2])
        self.assertNotEqual(clusters[3], clusters[4])
        self.assertEqual(clusters[3], "file:4.png")

    def test_paired_bootstrap_ci_frame_weighted_and_phipson_smyth(self) -> None:
        # Unequal cluster sizes: cluster A has 3 frames (+1.0 each), cluster B has 1 frame (+5.0)
        # Frame-weighted mean is (3 + 5) / 4 = 2.0 (unweighted cluster mean would be (1 + 5)/2 = 3.0)
        diffs = np.array([1.0, 1.0, 1.0, 5.0], dtype=np.float64)
        clusters = ["A", "A", "A", "B"]
        res = eval_pareto._paired_bootstrap_ci(diffs, clusters=clusters, n_boot=500, seed=42)
        self.assertAlmostEqual(res["mean_delta"], 2.0, places=5)
        self.assertEqual(res["n_clusters"], 2)
        self.assertEqual(res["n_frames"], 4)

        # Phipson-Smyth exact floor with strong positive signal across 12 clusters
        strong = np.full(12, 2.0, dtype=np.float64)
        strong_clusters = [f"c{i}" for i in range(12)]
        n_boot = 999
        res_strong = eval_pareto._paired_bootstrap_ci(strong, clusters=strong_clusters, n_boot=n_boot, seed=0)
        # With all diffs = +2.0, almost no random sign flip hits |mean| == 2.0 -> p >= 1 / (n_boot + 1)
        self.assertGreaterEqual(res_strong["p_value"], round(1.0 / (n_boot + 1), 6))
        self.assertLess(res_strong["p_value"], 0.01)

        # All-zero diffs -> exact p_value = (1 + n_boot) / (n_boot + 1) = 1.0
        zeros = np.zeros(10, dtype=np.float64)
        res_zero = eval_pareto._paired_bootstrap_ci(zeros, clusters=[f"z{i}" for i in range(10)], n_boot=200, seed=0)
        self.assertEqual(res_zero["p_value"], 1.0)

    def test_compute_paired_summary_includes_per_bucket_cis(self) -> None:
        cand = {
            "psnr": np.array([31.0, 31.5, 32.0, 32.5, 33.0, 33.5]),
            "ssim": np.array([0.95, 0.96, 0.94, 0.95, 0.97, 0.98]),
        }
        ref = {
            "psnr": np.array([30.0, 30.5, 31.0, 31.5, 32.0, 32.5]),
            "ssim": np.array([0.94, 0.95, 0.93, 0.94, 0.96, 0.97]),
        }
        clusters = [f"art_{i}" for i in range(6)]
        buckets = ["standard", "standard", "cel_flat", "cel_flat", "painterly_scenic", "painterly_scenic"]
        summary = eval_pareto._compute_paired_summary(cand, ref, clusters=clusters, buckets=buckets, n_boot=200, seed=7)
        self.assertIn("psnr", summary)
        self.assertIn("per_bucket", summary)
        for b in ("standard", "cel_flat", "painterly_scenic"):
            self.assertIn(b, summary["per_bucket"])
            self.assertAlmostEqual(summary["per_bucket"][b]["psnr"]["mean_delta"], 1.0, places=5)
            self.assertIn("p_value", summary["per_bucket"][b]["psnr"])

    def test_eval_pareto_main_end_to_end_provenance_fp16_and_worst_frames(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            frames_dir = root / "frames"
            ckpt_dir = root / "ckpts"
            base_dir = root / "base"
            frames_dir.mkdir()
            ckpt_dir.mkdir()
            base_dir.mkdir()

            rng = np.random.default_rng(0)
            manifest_rows = []
            for i, bucket in enumerate(["standard", "cel_flat", "painterly_scenic"]):
                img = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
                fname = f"f{i}.png"
                cv2.imwrite(str(frames_dir / fname), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                manifest_rows.append({"file": fname, "bucket": bucket, "artist": f"artist_{i}"})
            manifest_path = root / "holdout.json"
            manifest_path.write_text(json.dumps(manifest_rows), encoding="utf-8")

            cfg = ArtCNNRGBConfig(family="c", filters=4, blocks=1, scale=2)
            m1 = ArtCNNRGB(cfg, use_ecb=False).eval()
            m1.export_npz(ckpt_dir / "tiny.npz")
            m2 = ArtCNNRGB(cfg, use_ecb=False).eval()
            m2.export_npz(base_dir / "tiny.npz")

            out_json = root / "results.json"
            with (
                mock.patch.object(eval_pareto, "find_lpips_weights", return_value=None),
                mock.patch.object(eval_pareto, "find_dists_weights", return_value=None),
            ):
                eval_pareto.main(
                    [
                        "--ckpt-dir",
                        str(ckpt_dir),
                        "--baseline-dir",
                        str(base_dir),
                        "--holdout-manifest",
                        str(manifest_path),
                        "--frames-dir",
                        str(frames_dir),
                        "--output",
                        str(out_json),
                        "--scale",
                        "2",
                        "--fp16",
                    ]
                )

            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("provenance", data)
            prov = data["provenance"]
            self.assertEqual(prov["frame_count"], 3)
            self.assertEqual(prov["cluster_count"], 3)
            self.assertTrue(prov["fp16_weights"])
            self.assertTrue(prov["rgba8unorm_quantized"])
            self.assertEqual(prov["manifest_sha256"], hashlib.sha256(manifest_path.read_bytes()).hexdigest())

            tiny_model = [m for m in data["models"] if m["id"] == "tiny"][0]
            self.assertIn("worst_frames", tiny_model)
            self.assertEqual(len(tiny_model["worst_frames"]["lowest_psnr"]), 3)
            self.assertIn("paired_vs_baseline", data)
            self.assertIn("per_bucket", data["paired_vs_baseline"]["tiny"])

    def test_train_clean_stills_ci_guardrail_and_soup_grid(self) -> None:
        self.assertEqual(train_clean_stills.SOUP_ALPHAS, (0.0, 0.25, 0.50, 0.75, 1.0))

        # Mean delta is -0.20 (passes point check >= -0.35), but wide variance pushes ci95_lo < -0.35 -> MUST FAIL
        s1_psnr = np.full(10, 34.0, dtype=np.float64)
        cand_psnr = np.array([34.7, 34.6, 34.5, 34.4, 34.3, 33.2, 33.1, 33.0, 33.1, 33.1], dtype=np.float64)
        self.assertGreater(float((cand_psnr - s1_psnr).mean()), -0.35)
        clusters = [f"a{i}" for i in range(10)]
        ok, ci = train_clean_stills._passes_ci_guardrail(
            {"psnr": float(cand_psnr.mean()), "ssim": 0.960},
            cand_psnr,
            stage1_val_ssim=0.960,
            stage1_per_img_psnr=s1_psnr,
            val_clusters=clusters,
            psnr_guardrail=0.35,
        )
        self.assertFalse(ok)
        self.assertLess(ci["ci95_lo"], -0.35)

        # SSIM drop > 0.003 must fail even when PSNR delta is 0.0
        ok_ssim, _ = train_clean_stills._passes_ci_guardrail(
            {"psnr": 34.0, "ssim": 0.955},
            s1_psnr.copy(),
            stage1_val_ssim=0.960,
            stage1_per_img_psnr=s1_psnr,
            val_clusters=clusters,
            psnr_guardrail=0.35,
        )
        self.assertFalse(ok_ssim)

        # Tight -0.10 drop + SSIM retained within 0.003 must pass
        good_psnr = s1_psnr - 0.10
        ok_good, ci_good = train_clean_stills._passes_ci_guardrail(
            {"psnr": float(good_psnr.mean()), "ssim": 0.958},
            good_psnr,
            stage1_val_ssim=0.960,
            stage1_per_img_psnr=s1_psnr,
            val_clusters=clusters,
            psnr_guardrail=0.35,
        )
        self.assertTrue(ok_good)
        self.assertGreaterEqual(ci_good["ci95_lo"], -0.35)


if __name__ == "__main__":
    unittest.main()
