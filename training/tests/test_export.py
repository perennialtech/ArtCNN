# SPDX-FileCopyrightText: 2026 perennialtech contributors
# SPDX-License-Identifier: MIT

"""Tests for clean-still RGB models, WebGPU bundle export, and catalog integrity."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from export_web import DEFAULT_CATALOG, export_catalog
from webgpu_export import export_npz_to_webgpu, write_webgpu_bundle

REPO_ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = REPO_ROOT / "training" / "checkpoints"
WEB_MODELS_DIR = REPO_ROOT / "Web" / "models"


def _write_synthetic_npz(
    path: Path,
    *,
    family: str = "c",
    filters: int = 8,
    blocks: int = 2,
    scale: int = 2,
    skip_mode: str = "bilinear",
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    cfg = {
        "family": family,
        "filters": filters,
        "blocks": blocks,
        "in_channels": 3,
        "scale": scale,
        "activation": "prelu",
        "leaky_slope": 0.1,
        "input_skip": True,
        "skip_mode": skip_mode,
    }
    sd = {
        "config": np.array(json.dumps(cfg)),
        "conv0.W": rng.normal(0, 0.1, (filters, 3, 3, 3)).astype(np.float32),
        "conv0.b": rng.normal(0, 0.05, (filters,)).astype(np.float32),
        "mix_global.W": rng.normal(0, 0.1, (filters, filters, 3, 3)).astype(np.float32),
        "mix_global.b": rng.normal(0, 0.05, (filters,)).astype(np.float32),
        "features.W": rng.normal(0, 0.1, (3 * scale * scale, filters, 3, 3)).astype(np.float32),
        "features.b": rng.normal(0, 0.05, (3 * scale * scale,)).astype(np.float32),
    }
    n_internal = blocks if family == "c" else blocks * 2
    for i in range(n_internal):
        sd[f"internal.{i}.W"] = rng.normal(0, 0.1, (filters, filters, 3, 3)).astype(np.float32)
        sd[f"internal.{i}.b"] = rng.normal(0, 0.05, (filters,)).astype(np.float32)
    for i in range(blocks):
        sd[f"prelu.{i}"] = np.full((filters,), 0.15, dtype=np.float32)
    np.savez(path, **sd)


class WebGPUExportTests(unittest.TestCase):
    def test_committed_catalog_matches_checkpoints(self) -> None:
        catalog = json.loads((WEB_MODELS_DIR / "catalog.json").read_text(encoding="utf-8"))
        self.assertEqual(catalog["format"], "artcnn-webgpu-rgb-catalog")
        self.assertGreaterEqual(len(catalog["models"]), 3)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for entry in catalog["models"]:
                committed_json = json.loads((WEB_MODELS_DIR / entry["manifest"]).read_text(encoding="utf-8"))
                committed_bin = (WEB_MODELS_DIR / entry["weights"]).read_bytes()
                committed_f16 = (WEB_MODELS_DIR / entry["weights_f16"]).read_bytes()
                self.assertEqual(len(committed_bin), entry["weights_bytes"])
                self.assertEqual(hashlib.sha256(committed_bin).hexdigest(), entry["weights_sha256"])
                self.assertEqual(len(committed_f16), entry["weights_f16_bytes"])
                self.assertEqual(hashlib.sha256(committed_f16).hexdigest(), entry["weights_f16_sha256"])
                self.assertEqual(len(committed_f16) * 2, len(committed_bin))
                self.assertEqual(len(committed_bin) % 16, 0)
                self.assertEqual(len(committed_f16) % 8, 0)

                ckpt = CKPT_DIR / f"{entry['id']}.npz"
                self.assertTrue(ckpt.exists(), f"Missing checkpoint {ckpt}")
                _, fresh_bin, fresh_f16, fresh_manifest = write_webgpu_bundle(ckpt, tmp_dir, name=entry["id"])
                expected_manifest = dict(committed_json)
                expected_manifest.setdefault("skip_mode", "bilinear")
                self.assertEqual(expected_manifest, fresh_manifest)
                self.assertEqual(committed_bin, fresh_bin.read_bytes())
                self.assertEqual(committed_f16, fresh_f16.read_bytes())

    def test_export_scale2_and_scale4_with_skip_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for scale in (2, 4):
                for skip_mode in ("bilinear", "catmull_rom"):
                    ckpt = tmp_dir / f"synth_s{scale}_{skip_mode}.npz"
                    _write_synthetic_npz(ckpt, filters=8, blocks=3, scale=scale, skip_mode=skip_mode, seed=scale * 10)
                    manifest, bin_f32, bin_f16 = export_npz_to_webgpu(ckpt)
                    self.assertEqual(manifest["scale"], scale)
                    self.assertEqual(manifest["skip_mode"], skip_mode)
                    feat_layer = manifest["layers"][-1]
                    self.assertEqual(feat_layer["role"], "features_d2s")
                    self.assertEqual(feat_layer["c_out"], 3 * scale * scale)
                    self.assertEqual(len(bin_f16) * 2, len(bin_f32))
                    self.assertEqual(len(bin_f32) % 16, 0)
                    self.assertEqual(len(bin_f16) % 8, 0)

    def test_default_catalog_entries_and_graceful_skip(self) -> None:
        ids = [row[0] for row in DEFAULT_CATALOG]
        self.assertNotIn("ArtCNN_C4F16_Clean", ids)
        self.assertEqual(
            ids,
            [
                "ArtCNN_C3F8_Clean",
                "ArtCNN_C4F32_Clean",
                "ArtCNN_R6F48_Clean",
                "ArtCNN_C3F8_Clean_4x",
                "ArtCNN_C4F32_Clean_4x",
            ],
        )
        expected_meta = {
            "ArtCNN_C3F8_Clean": (2, "catmull_rom"),
            "ArtCNN_C4F32_Clean": (2, "bilinear"),
            "ArtCNN_R6F48_Clean": (2, "bilinear"),
            "ArtCNN_C3F8_Clean_4x": (4, "catmull_rom"),
            "ArtCNN_C4F32_Clean_4x": (4, "bilinear"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            catalog_path = export_catalog(CKPT_DIR, out_dir, pareto_json=None)
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            exported_ids = [m["id"] for m in catalog["models"]]
            self.assertEqual(exported_ids, list(expected_meta.keys()))
            for m in catalog["models"]:
                exp_scale, exp_skip = expected_meta[m["id"]]
                self.assertEqual(m["scale"], exp_scale)
                self.assertEqual(m["skip_mode"], exp_skip)

        # Verify graceful skipping when only a subset of checkpoints is present
        with tempfile.TemporaryDirectory() as tmp_ckpt, tempfile.TemporaryDirectory() as tmp_out:
            subset_ckpt = Path(tmp_ckpt) / "ArtCNN_C3F8_Clean.npz"
            subset_ckpt.write_bytes((CKPT_DIR / "ArtCNN_C3F8_Clean.npz").read_bytes())
            catalog_path = export_catalog(Path(tmp_ckpt), Path(tmp_out), pareto_json=None)
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            self.assertEqual([m["id"] for m in catalog["models"]], ["ArtCNN_C3F8_Clean"])


class PyTorchModelTests(unittest.TestCase):
    def test_catmull_rom_and_ecb_mix_global_folding(self) -> None:
        try:
            import torch
            from models import ArtCNNRGB, ArtCNNRGBConfig, catmull_rom_upsample, catmull_rom_weights
        except ImportError:
            self.skipTest("torch not installed in base environment")

        torch.manual_seed(42)
        x = torch.rand((1, 3, 10, 12), dtype=torch.float32, requires_grad=True)

        # Verify separable Catmull-Rom matches explicit 2D coordinate formula & is differentiable
        for scale in (2, 4):
            y = catmull_rom_upsample(x, scale)
            self.assertEqual(tuple(y.shape), (1, 3, 10 * scale, 12 * scale))
            y.sum().backward()
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(x.grad).all())
            x.grad.zero_()

            # Constant input preserved exactly
            const = torch.full((1, 3, 5, 6), 0.37, dtype=torch.float32)
            self.assertLess((catmull_rom_upsample(const, scale) - 0.37).abs().max().item(), 1e-6)

            # Spot-check against explicit coordinate formula
            x_np = x.detach().numpy()[0]
            y_np = y.detach().numpy()[0]
            for oy in (0, 1, 5, 10 * scale - 1):
                v = (oy + 0.5) / scale - 0.5
                iy = math.floor(v)
                wy = catmull_rom_weights(v - iy)
                for ox in (0, 1, 7, 12 * scale - 1):
                    u = (ox + 0.5) / scale - 0.5
                    ix = math.floor(u)
                    wx = catmull_rom_weights(u - ix)
                    for c in range(3):
                        acc = 0.0
                        for dy in range(4):
                            cy = max(0, min(9, iy - 1 + dy))
                            for dx in range(4):
                                cx = max(0, min(11, ix - 1 + dx))
                                acc += float(x_np[c, cy, cx]) * wx[dx] * wy[dy]
                        self.assertAlmostEqual(float(y_np[c, oy, ox]), acc, places=5)

        # Verify FoldableECB on mix_global folds losslessly for scale=2 and scale=4
        with tempfile.TemporaryDirectory() as tmp:
            for scale in (2, 4):
                for skip_mode in ("bilinear", "catmull_rom"):
                    cfg = ArtCNNRGBConfig(family="c", filters=8, blocks=2, scale=scale, skip_mode=skip_mode)
                    model = ArtCNNRGB(cfg, use_ecb=True).eval()
                    self.assertTrue(model.mix_global.use_ecb)
                    with torch.no_grad():
                        for p in model.parameters():
                            p.normal_(0.0, 0.05)
                    x_test = torch.rand((1, 3, 12, 14), dtype=torch.float32)
                    with torch.no_grad():
                        y_ecb = model(x_test)
                    ckpt = Path(tmp) / f"ecb_s{scale}_{skip_mode}.npz"
                    model.export_npz(ckpt)
                    loaded = ArtCNNRGB.from_npz(ckpt).eval()
                    with torch.no_grad():
                        y_folded = loaded(x_test)
                    max_diff = (y_ecb - y_folded).abs().max().item()
                    self.assertLess(max_diff, 1e-5, f"Folded ECB mismatch for scale={scale} {skip_mode}: {max_diff}")


if __name__ == "__main__":
    unittest.main()
