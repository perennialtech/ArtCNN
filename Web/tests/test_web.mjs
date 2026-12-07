// SPDX-FileCopyrightText: 2026 perennialtech contributors
// SPDX-License-Identifier: MIT

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  bilinear2xRgba,
  catmullRomUpscalePlane,
  catmullRomUpscaleRgba,
  float16ToFloat32,
} from "../src/color.js";
import { CpuUpscaler } from "../src/cpu.js";
import {
  buildBufferToTextureShader,
  buildConvDenseShader,
  buildConvIn3Shader,
  buildConvWinogradF23Shader,
  buildFinalD2SRgbOutShader,
  buildFinalD2SWinogradF23Shader,
  buildPresentShader,
  useWinogradD2S,
  useWinogradF23,
} from "../src/shaders.js";
import { planTiles } from "../src/tiling.js";
import {
  buildWebGLConvDenseFrag,
  buildWebGLConvIn3Frag,
  buildWebGLD2SShuffleFrag,
  buildWebGLPresentFrag,
} from "../src/webgl.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(WEB_DIR, "..");
const MODELS_DIR = path.join(WEB_DIR, "models");

function loadBundleFromDisk(modelId, precision = "f32") {
  const manifest = JSON.parse(fs.readFileSync(path.join(MODELS_DIR, `${modelId}.json`), "utf8"));
  const file = precision === "f16" ? manifest.weights_f16_file : manifest.weights_file;
  const weights = new Uint8Array(fs.readFileSync(path.join(MODELS_DIR, file)));
  return { manifest, weights, precision };
}

test("planTiles returns single tile when image fits and full coverage when tiled", () => {
  const single = planTiles(128, 96, 256, 16);
  assert.equal(single.length, 1);
  assert.deepEqual(single[0], {
    srcX: 0, srcY: 0, srcW: 128, srcH: 96,
    validX: 0, validY: 0, validW: 128, validH: 96,
    dstX: 0, dstY: 0,
  });

  const grid = planTiles(300, 280, 128, 16);
  assert.equal(grid.length, 3 * 3);
  let covered = 0;
  for (const t of grid) {
    assert.ok(t.srcX >= 0 && t.srcY >= 0);
    assert.ok(t.srcX + t.srcW <= 300 && t.srcY + t.srcH <= 280);
    assert.equal(t.validX, t.dstX - t.srcX);
    assert.equal(t.validY, t.dstY - t.srcY);
    covered += t.validW * t.validH;
  }
  assert.equal(covered, 300 * 280);
});

test("bilinear2xRgba and catmullRomUpscaleRgba preserve constant color and scale dimensions", () => {
  const rgba = new Uint8ClampedArray(3 * 2 * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = 120;
    rgba[i + 1] = 180;
    rgba[i + 2] = 60;
    rgba[i + 3] = 200;
  }
  const out = bilinear2xRgba(rgba, 3, 2);
  assert.equal(out.length, 6 * 4 * 4);
  assert.equal(out[0], 120);
  assert.equal(out[1], 180);
  assert.equal(out[2], 60);
  assert.equal(out[3], 200);

  for (const scale of [2, 4]) {
    const cr = catmullRomUpscaleRgba(rgba, 3, 2, scale);
    assert.equal(cr.length, 3 * scale * 2 * scale * 4);
    assert.equal(cr[0], 120);
    assert.equal(cr[1], 180);
    assert.equal(cr[2], 60);
    assert.equal(cr[3], 200);

    const plane = new Float32Array(3 * 2).fill(0.42);
    const crPlane = catmullRomUpscalePlane(plane, 3, 2, scale);
    assert.equal(crPlane.length, 3 * scale * 2 * scale);
    for (const v of crPlane) {
      assert.ok(Math.abs(v - 0.42) < 1e-6);
    }
  }
});

test("float16ToFloat32 decodes IEEE-754 binary16 values accurately", () => {
  const u16 = new Uint16Array([0x0000, 0x8000, 0x3c00, 0xc000, 0x3800, 0x0400]);
  const f32 = float16ToFloat32(u16);
  assert.equal(f32[0], 0);
  assert.equal(Object.is(f32[1], -0), true);
  assert.equal(f32[2], 1.0);
  assert.equal(f32[3], -2.0);
  assert.equal(f32[4], 0.5);
  assert.ok(Math.abs(f32[5] - Math.pow(2, -14)) < 1e-9);
});

test("WGSL shader builders emit valid f32/f16 shaders for scale 2/4 and bilinear/catmull_rom", () => {
  for (const useF16 of [false, true]) {
    const sIn = buildConvIn3Shader({ cOutV4: 4, useF16 });
    const sDense = buildConvDenseShader({ cInV4: 4, cOutV4: 4, activation: "leaky_relu", leakySlope: 0.1, residualAdd: true, useF16 });
    const sWino = buildConvWinogradF23Shader({ cInV4: 8, cOutV4: 8, activation: "prelu", preluSlopes: new Array(32).fill(0.1), residualAdd: true, useF16, useSubgroups: false });
    const sWinoSub = buildConvWinogradF23Shader({ cInV4: 12, cOutV4: 12, activation: "prelu", preluSlopes: new Array(48).fill(0.1), residualAdd: false, useF16, useSubgroups: true, maxWorkgroupStorageBytes: 32768 });
    const sD2SWino = buildFinalD2SWinogradF23Shader({ cInV4: 8, scale: 2, inputSkip: true, skipMode: "bilinear", useF16, useSubgroups: true, maxWorkgroupStorageBytes: 32768 });
    assert.match(sIn, /var<storage, read> srcBuf: array<u32>/);
    assert.match(sIn, /unpack4x8unorm/);
    assert.match(sDense, /var<storage, read> resBuf:/);
    assert.match(sDense, /acc \+= resBuf\[p \* planeStride \+ outPix\];/);
    assert.match(sWino, /var<workgroup> lds:/);
    assert.match(sWino, /var<storage, read> resBuf:/);
    assert.doesNotMatch(sWino, /enable subgroups;/);
    assert.match(sWinoSub, /enable subgroups;/);
    assert.match(sWinoSub, /@builtin\(subgroup_id\)/);
    assert.match(sWinoSub, /subgroupBroadcastFirst\(sgBase >> 6u\)/);
    assert.match(sD2SWino, /array<vec2<u32>>/);
    assert.match(sD2SWino, /pack4x8unorm/);
    if (useF16) {
      assert.match(sIn, /^enable f16;/);
      assert.match(sDense, /mat4x4<f16>/);
      assert.match(sWino, /mat4x4<f16>/);
      assert.match(sD2SWino, /mat4x4<f16>/);
    }

    for (const scale of [2, 4]) {
      for (const skipMode of ["bilinear", "catmull_rom"]) {
        const sFinal = buildFinalD2SRgbOutShader({ cInV4: 4, scale, inputSkip: true, skipMode, useF16 });
        if (scale === 2) {
          assert.match(sFinal, /var acc2 = params\[2\];/);
          assert.match(sFinal, /array<vec2<u32>>/);
        } else {
          assert.match(sFinal, /var acc11 = params\[11\];/);
          assert.match(sFinal, /array<vec4<u32>>/);
        }
        assert.match(sFinal, /var<workgroup> srcTile:/);
        assert.match(sFinal, /pack4x8unorm/);
        if (useF16) {
          assert.match(sFinal, /vec3<f32>\(f32\(rVal\)/);
        }
      }
    }
  }
  assert.equal(useWinogradF23({ cInV4: 2, cOutV4: 2 }), false);
  assert.equal(useWinogradF23({ cInV4: 8, cOutV4: 8 }), true);
  assert.equal(useWinogradD2S({ cInV4: 8, scale: 2, useF16: true, maxWorkgroupStorageBytes: 16384 }), true);
  assert.equal(useWinogradD2S({ cInV4: 8, scale: 2, useF16: false, maxWorkgroupStorageBytes: 16384 }), false);
  assert.equal(useWinogradD2S({ cInV4: 8, scale: 2, useF16: false, maxWorkgroupStorageBytes: 32768 }), true);
  assert.equal(useWinogradD2S({ cInV4: 8, scale: 4, useF16: true, maxWorkgroupStorageBytes: 32768 }), false);
  assert.match(buildBufferToTextureShader(), /textureStore/);
  assert.match(buildPresentShader(), /fn fsMain/);

  // WebGL 2 GLSL ES 3.00 shader builders
  const glIn = buildWebGLConvIn3Frag({ pCount: 4, activation: "prelu", hasPrelu: true });
  const glDense = buildWebGLConvDenseFrag({ cInV4: 8, pCount: 6, activation: "prelu", hasPrelu: true, residualAdd: true });
  const glD2SConv = buildWebGLConvDenseFrag({ cInV4: 8, pCount: 3, activation: "none", fuseInputSkip: true });
  assert.match(glIn, /^#version 300 es/);
  assert.match(glIn, /layout\(std140\) uniform WBlock/);
  assert.match(glIn, /layout\(location = 3\) out vec4 out3;/);
  assert.match(glDense, /uniform highp sampler2DArray uResTex;/);
  assert.match(glDense, /layout\(location = 5\) out vec4 out5;/);
  assert.match(glDense, /uW\[431\] \* v/);
  assert.match(glD2SConv, /uniform highp sampler2DArray uSkipTex;/);
  for (const scale of [2, 4]) {
    for (const skipMode of ["bilinear", "catmull_rom"]) {
      const glShuf = buildWebGLD2SShuffleFrag({ scale, inputSkip: true, skipMode });
      assert.match(glShuf, /^#version 300 es/);
      assert.match(glShuf, /floor\(outRgba \* 255\.0 \+ 0\.5\) \/ 255\.0/);
      if (skipMode === "catmull_rom") {
        assert.match(glShuf, /vec4 catmullRomW/);
      } else {
        assert.match(glShuf, /mix\(mix\(v00, v10, f\.x\)/);
      }
    }
  }
  assert.match(buildWebGLPresentFrag(), /1\.0 - gl_FragCoord\.y \/ uCanvasSize\.y/);
});

test("CpuUpscaler matches catalog models, overlap tiling is seam-free, and FP16 matches FP32", () => {
  const catalog = JSON.parse(fs.readFileSync(path.join(MODELS_DIR, "catalog.json"), "utf8"));
  assert.equal(catalog.format, "artcnn-webgpu-rgb-catalog");
  assert.ok(catalog.models.length >= 3);

  const w = 28;
  const h = 24;
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    rgba[i * 4] = (i * 37 + 13) % 256;
    rgba[i * 4 + 1] = (i * 53 + 7) % 256;
    rgba[i * 4 + 2] = (i * 97 + 29) % 256;
    rgba[i * 4 + 3] = 200;
  }

  for (const entry of catalog.models) {
    const b32 = loadBundleFromDisk(entry.id, "f32");
    const b16 = loadBundleFromDisk(entry.id, "f16");
    const up32 = new CpuUpscaler(b32);
    const up16 = new CpuUpscaler(b16);
    const scale = entry.scale || 2;

    const full = up32.upscaleRgba(rgba, w, h, { scale, tileSize: 256 });
    const tiled = up32.upscaleRgba(rgba, w, h, { scale, tileSize: 12, overlap: 16 });
    assert.equal(full.length, w * scale * h * scale * 4);
    assert.deepEqual(tiled, full, `${entry.id} tiled output diverged from full-frame`);

    // Alpha preserved
    assert.equal(full[3], 200);

    // FP16 parity (within 2 LSBs)
    const out16 = up16.upscaleRgba(rgba, w, h, { scale, tileSize: 256 });
    let maxL1 = 0;
    for (let i = 0; i < full.length; i++) {
      maxL1 = Math.max(maxL1, Math.abs(full[i] - out16[i]));
    }
    assert.ok(maxL1 <= 2, `${entry.id} f16 vs f32 max diff ${maxL1} > 2`);
  }

  // 4x chained upscale check
  const fast = new CpuUpscaler(loadBundleFromDisk(catalog.models[0].id, "f32"));
  const out4x = fast.upscaleRgba(rgba, w, h, { scale: 4, tileSize: 256 });
  assert.equal(out4x.length, w * 4 * h * 4 * 4);
});

test("PyTorch <-> JS CPU parity (< 1e-4) for scale=2 & scale=4 and bilinear & catmull_rom", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "artcnn-parity-"));
  try {
    const pyScript = `
import json, sys
from pathlib import Path
import numpy as np
import torch
from models import ArtCNNRGB, ArtCNNRGBConfig
from webgpu_export import write_webgpu_bundle

out_dir = Path(sys.argv[1])
h, w = 12, 14
rng = np.random.default_rng(1234)
img_u8 = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
x = torch.from_numpy(img_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
img_u8.tofile(out_dir / "input_rgb.bin")

cases = []
for scale in (2, 4):
    for skip_mode in ("bilinear", "catmull_rom"):
        torch.manual_seed(scale * 100 + (1 if skip_mode == "catmull_rom" else 0))
        cfg = ArtCNNRGBConfig(family="c", filters=8, blocks=2, scale=scale, skip_mode=skip_mode)
        model = ArtCNNRGB(cfg, use_ecb=True).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(0.0, 0.04)
            y = model(x).squeeze(0).contiguous().numpy().astype(np.float32)
        name = f"s{scale}_{skip_mode}"
        ckpt = out_dir / f"{name}.npz"
        model.export_npz(ckpt)
        write_webgpu_bundle(ckpt, out_dir, name=name)
        y.tofile(out_dir / f"{name}_ref.f32")
        cases.append({"name": name, "scale": scale, "skip_mode": skip_mode, "h": h, "w": w})

(out_dir / "cases.json").write_text(json.dumps(cases))
`;
    const venvPython = path.join(REPO_ROOT, ".venv", "bin", "python");
    const env = { ...process.env, PYTHONPATH: path.join(REPO_ROOT, "training") };
    if (fs.existsSync(venvPython)) {
      execFileSync(venvPython, ["-c", pyScript, tmpDir], { cwd: REPO_ROOT, env, stdio: "pipe" });
    } else {
      execFileSync("uv", ["run", "--frozen", "--group", "training", "python", "-c", pyScript, tmpDir], {
        cwd: REPO_ROOT,
        env,
        stdio: "pipe",
      });
    }

    const cases = JSON.parse(fs.readFileSync(path.join(tmpDir, "cases.json"), "utf8"));
    const inputRgb = fs.readFileSync(path.join(tmpDir, "input_rgb.bin"));
    for (const c of cases) {
      const { name, scale, skip_mode, h, w } = c;
      const manifest = JSON.parse(fs.readFileSync(path.join(tmpDir, `${name}.json`), "utf8"));
      const weights = new Uint8Array(fs.readFileSync(path.join(tmpDir, manifest.weights_file)));
      assert.equal(manifest.scale, scale);
      assert.equal(manifest.skip_mode, skip_mode);

      const n = w * h;
      const r = new Float32Array(n);
      const g = new Float32Array(n);
      const b = new Float32Array(n);
      const rgba = new Uint8ClampedArray(n * 4);
      for (let i = 0; i < n; i++) {
        rgba[i * 4] = inputRgb[i * 3];
        rgba[i * 4 + 1] = inputRgb[i * 3 + 1];
        rgba[i * 4 + 2] = inputRgb[i * 3 + 2];
        rgba[i * 4 + 3] = 255;
        r[i] = inputRgb[i * 3] / 255;
        g[i] = inputRgb[i * 3 + 1] / 255;
        b[i] = inputRgb[i * 3 + 2] / 255;
      }

      const up = new CpuUpscaler({ manifest, weights, precision: "f32" });
      const jsFloat = up.upscalePlanarRgbFloat(r, g, b, w, h);
      const refBuf = fs.readFileSync(path.join(tmpDir, `${name}_ref.f32`));
      const ref = new Float32Array(refBuf.buffer, refBuf.byteOffset, refBuf.byteLength / 4);
      const planeOut = w * scale * h * scale;
      assert.equal(ref.length, planeOut * 3);

      let maxErr = 0;
      for (let i = 0; i < planeOut; i++) {
        maxErr = Math.max(
          maxErr,
          Math.abs(jsFloat.r[i] - ref[i]),
          Math.abs(jsFloat.g[i] - ref[planeOut + i]),
          Math.abs(jsFloat.b[i] - ref[planeOut * 2 + i]),
        );
      }
      assert.ok(maxErr < 1e-4, `${name}: PyTorch vs JS CPU max abs error ${maxErr} >= 1e-4`);

      // Also verify full-frame vs tiled RGBA parity for native 2x and native 4x
      const fullRgba = up.upscaleRgba(rgba, w, h, { scale, tileSize: 256 });
      const tiledRgba = up.upscaleRgba(rgba, w, h, { scale, tileSize: 8, overlap: 12 });
      assert.equal(fullRgba.length, planeOut * 4);
      assert.deepEqual(tiledRgba, fullRgba, `${name}: tiled RGBA diverged from full-frame`);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
