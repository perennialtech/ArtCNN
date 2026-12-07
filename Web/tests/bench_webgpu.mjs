// SPDX-FileCopyrightText: 2026 perennialtech contributors
// SPDX-License-Identifier: MIT

/**
 * Headless Chromium WebGPU parity verifier & wall-clock benchmark for ArtCNN.
 *
 * Launches /usr/bin/chromium --headless=new with WebGPU enabled, verifies:
 *   1. WebGPU f32 vs JS CPU f32 parity across scale=2/4 and bilinear/catmull_rom
 *   2. On-GPU tiled stitching (tileSize=256) vs single-tile (tileSize=512) exact parity on 512x512
 *   3. Real WebGPU wall-clock latency (ms) on 512x512 and 1024x1024 for:
 *      - C3F8  (2x & 4x, bilinear vs catmull_rom)
 *      - C4F32 (2x & 4x, bilinear vs catmull_rom)
 *
 * Usage:
 *   node Web/tests/bench_webgpu.mjs
 */

import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(WEB_DIR, "..");

const BENCH_MODELS = [
  { id: "C3F8_2x_bilinear", family: "c", blocks: 3, filters: 8, scale: 2, skip_mode: "bilinear" },
  { id: "C3F8_2x_catmull_rom", family: "c", blocks: 3, filters: 8, scale: 2, skip_mode: "catmull_rom" },
  { id: "C3F8_4x_bilinear", family: "c", blocks: 3, filters: 8, scale: 4, skip_mode: "bilinear" },
  { id: "C3F8_4x_catmull_rom", family: "c", blocks: 3, filters: 8, scale: 4, skip_mode: "catmull_rom" },
  { id: "C4F32_2x_bilinear", family: "c", blocks: 4, filters: 32, scale: 2, skip_mode: "bilinear" },
  { id: "C4F32_2x_catmull_rom", family: "c", blocks: 4, filters: 32, scale: 2, skip_mode: "catmull_rom" },
  { id: "C4F32_4x_bilinear", family: "c", blocks: 4, filters: 32, scale: 4, skip_mode: "bilinear" },
  { id: "C4F32_4x_catmull_rom", family: "c", blocks: 4, filters: 32, scale: 4, skip_mode: "catmull_rom" },
];

function generateBenchBundles(outDir) {
  const pyScript = `
import json, sys
from pathlib import Path
import numpy as np
from webgpu_export import write_webgpu_bundle

out_dir = Path(sys.argv[1])
specs = json.loads(sys.argv[2])

for idx, s in enumerate(specs):
    rng = np.random.default_rng(1000 + idx)
    f = s["filters"]
    blocks = s["blocks"]
    scale = s["scale"]
    cfg = {
        "family": s["family"],
        "filters": f,
        "blocks": blocks,
        "in_channels": 3,
        "scale": scale,
        "activation": "prelu",
        "leaky_slope": 0.1,
        "input_skip": True,
        "skip_mode": s["skip_mode"],
    }
    sd = {
        "config": np.array(json.dumps(cfg)),
        "conv0.W": rng.normal(0, 0.08, (f, 3, 3, 3)).astype(np.float32),
        "conv0.b": rng.normal(0, 0.02, (f,)).astype(np.float32),
        "mix_global.W": rng.normal(0, 0.05, (f, f, 3, 3)).astype(np.float32),
        "mix_global.b": rng.normal(0, 0.01, (f,)).astype(np.float32),
        "features.W": rng.normal(0, 0.04, (3 * scale * scale, f, 3, 3)).astype(np.float32),
        "features.b": rng.normal(0, 0.01, (3 * scale * scale,)).astype(np.float32),
    }
    for i in range(blocks):
        sd[f"internal.{i}.W"] = rng.normal(0, 0.06, (f, f, 3, 3)).astype(np.float32)
        sd[f"internal.{i}.b"] = rng.normal(0, 0.01, (f,)).astype(np.float32)
        sd[f"prelu.{i}"] = np.full((f,), 0.15, dtype=np.float32)
    ckpt = out_dir / f"{s['id']}.npz"
    np.savez(ckpt, **sd)
    write_webgpu_bundle(ckpt, out_dir, name=s["id"])
`;
  const venvPython = path.join(REPO_ROOT, ".venv", "bin", "python");
  const env = { ...process.env, PYTHONPATH: path.join(REPO_ROOT, "training") };
  if (fs.existsSync(venvPython)) {
    execFileSync(venvPython, ["-c", pyScript, outDir, JSON.stringify(BENCH_MODELS)], {
      cwd: REPO_ROOT,
      env,
      stdio: "pipe",
    });
  } else {
    execFileSync("uv", ["run", "--frozen", "python", "-c", pyScript, outDir, JSON.stringify(BENCH_MODELS)], {
      cwd: REPO_ROOT,
      env,
      stdio: "pipe",
    });
  }
}

function buildBenchHtml() {
  return `<!doctype html>
<html>
<head><meta charset="utf-8"><title>ArtCNN WebGPU Benchmark</title></head>
<body>
<script type="module">
import { CpuUpscaler, WebGPUUpscaler, loadModel } from "/src/index.js";

const MODELS = ${JSON.stringify(BENCH_MODELS)};

function makePatternRgba(w, h) {
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      rgba[i] = (x * 13 + y * 29 + ((x ^ y) & 31) * 5) & 255;
      rgba[i + 1] = (x * 7 + y * 43 + ((x + y) & 63) * 3) & 255;
      rgba[i + 2] = (x * 31 + y * 11 + ((x * 3 ^ y * 5) & 31) * 7) & 255;
      rgba[i + 3] = 255;
    }
  }
  return rgba;
}

function maxAbsDiff(a, b) {
  if (a.length !== b.length) return Infinity;
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

const report = { ok: false, adapter: null, parity: [], tileStitch: [], edgeCases: [], benchmarks: [], shippedParity: [], shippedBenchmarks: [], error: null };

try {
  if (!navigator.gpu) throw new Error("navigator.gpu is unavailable");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter available");

  const hasF16 = adapter.features.has("shader-f16");
  const hasSubgroups = adapter.features.has("subgroups");
  report.adapter = {
    vendor: adapter.info?.vendor ?? "",
    architecture: adapter.info?.architecture ?? "",
    device: adapter.info?.device ?? "",
    description: adapter.info?.description ?? "",
    isFallbackAdapter: Boolean(adapter.isFallbackAdapter),
    shaderF16: hasF16,
    subgroups: hasSubgroups,
    subgroupMaxSize: adapter.info?.subgroupMaxSize ?? null,
    maxTextureDimension2D: adapter.limits.maxTextureDimension2D,
  };

  const reqFeatures = [];
  if (hasF16) reqFeatures.push("shader-f16");
  if (hasSubgroups) reqFeatures.push("subgroups");
  const deviceDesc = {};
  if (reqFeatures.length) deviceDesc.requiredFeatures = reqFeatures;
  if (adapter.limits?.maxComputeWorkgroupStorageSize > 16384) {
    deviceDesc.requiredLimits = {
      maxComputeWorkgroupStorageSize: Math.min(adapter.limits.maxComputeWorkgroupStorageSize, 32768),
    };
  }
  const device = await adapter.requestDevice(Object.keys(deviceDesc).length ? deviceDesc : undefined);
  const uncapturedErrors = [];
  device.addEventListener("uncapturederror", (e) => uncapturedErrors.push(e.error?.message || String(e.error)));

  // 1. CPU vs WebGPU parity on 64x48 (tiled with tileSize=32, overlap=12) for C3F8 variants + C4F32 2x Catmull-Rom (Winograd D2S)
  const pw = 64, ph = 48;
  const pImg = makePatternRgba(pw, ph);
  for (const spec of [...MODELS.slice(0, 4), MODELS[5]]) {
    const modelF32 = await loadModel("/bundles/" + spec.id + ".json", { precision: "f32" });
    const cpu = new CpuUpscaler(modelF32);
    const gpuF32 = await WebGPUUpscaler.create(modelF32, { device });
    const cpuOut = cpu.upscaleRgba(pImg, pw, ph, { scale: spec.scale, tileSize: 32, overlap: 12 });
    const gpuOut = await gpuF32.upscaleRgba(pImg, pw, ph, { scale: spec.scale, tileSize: 32, overlap: 12 });
    const diffF32 = maxAbsDiff(cpuOut, gpuOut);
    gpuF32.destroy();
    cpu.destroy();

    let diffF16 = null;
    if (hasF16) {
      const modelF16 = await loadModel("/bundles/" + spec.id + ".json", { precision: "f16" });
      const gpuF16 = await WebGPUUpscaler.create(modelF16, { device });
      const gpuOut16 = await gpuF16.upscaleRgba(pImg, pw, ph, { scale: spec.scale, tileSize: 32, overlap: 12 });
      diffF16 = maxAbsDiff(cpuOut, gpuOut16);
      gpuF16.destroy();
    }
    report.parity.push({ id: spec.id, maxDiffF32: diffF32, maxDiffF16: diffF16 });
  }

  // 2. On-GPU tiled stitching (tileSize=256) vs single-tile (tileSize=512) exact parity on 512x512
  const img512 = makePatternRgba(512, 512);
  const img1024 = makePatternRgba(1024, 1024);

  for (const spec of [MODELS[0], MODELS[1], MODELS[2], MODELS[3]]) {
    const prec = hasF16 ? "f16" : "f32";
    const model = await loadModel("/bundles/" + spec.id + ".json", { precision: prec });
    const gpu = await WebGPUUpscaler.create(model, { device });
    const full = await gpu.upscaleRgba(img512, 512, 512, { scale: spec.scale, tileSize: 512 });
    const stitched = await gpu.upscaleRgba(img512, 512, 512, { scale: spec.scale, tileSize: 256, overlap: 16 });
    report.tileStitch.push({ id: spec.id, precision: prec, maxDiff: maxAbsDiff(full, stitched) });
    gpu.destroy();
  }

  // 3. Wall-clock WebGPU benchmarks on 512x512 and 1024x1024 for all 8 models
  const precisions = hasF16 ? ["f16", "f32"] : ["f32"];
  for (const spec of MODELS) {
    for (const prec of precisions) {
      const model = await loadModel("/bundles/" + spec.id + ".json", { precision: prec });
      const gpu = await WebGPUUpscaler.create(model, { device });

      // Warmup + 3 timed runs for 512x512
      await gpu.upscaleRgba(img512, 512, 512, { scale: spec.scale, tileSize: 256 });
      const t512 = [];
      for (let r = 0; r < 3; r++) {
        const t0 = performance.now();
        await gpu.upscaleRgba(img512, 512, 512, { scale: spec.scale, tileSize: 256 });
        t512.push(performance.now() - t0);
      }

      // Warmup + 3 timed runs for 1024x1024
      await gpu.upscaleRgba(img1024, 1024, 1024, { scale: spec.scale, tileSize: 256 });
      const t1024 = [];
      for (let r = 0; r < 3; r++) {
        const t0 = performance.now();
        await gpu.upscaleRgba(img1024, 1024, 1024, { scale: spec.scale, tileSize: 256 });
        t1024.push(performance.now() - t0);
      }

      report.benchmarks.push({
        id: spec.id,
        precision: prec,
        scale: spec.scale,
        skipMode: spec.skip_mode,
        ms512: Number(median(t512).toFixed(2)),
        ms1024: Number(median(t1024).toFixed(2)),
      });
      gpu.destroy();
    }
  }

  // 4. Real shipped bundles from Web/models/catalog.json (parity + 512x512 & 1024x1024 latency)
  const catalogRes = await fetch("/models/catalog.json");
  if (catalogRes.ok) {
    const catalog = await catalogRes.json();
    for (const entry of catalog.models) {
      const modelUrl = "/models/" + entry.manifest;
      const scale = entry.scale || 2;
      const modelF32 = await loadModel(modelUrl, { precision: "f32" });
      const cpu = new CpuUpscaler(modelF32);
      const gpuF32 = await WebGPUUpscaler.create(modelF32, { device });
      const cpuOut = cpu.upscaleRgba(pImg, pw, ph, { scale, tileSize: 32, overlap: 12 });
      const gpuOut = await gpuF32.upscaleRgba(pImg, pw, ph, { scale, tileSize: 32, overlap: 12 });
      const diffF32 = maxAbsDiff(cpuOut, gpuOut);
      gpuF32.destroy();
      cpu.destroy();

      let diffF16 = null;
      if (hasF16) {
        const modelF16 = await loadModel(modelUrl, { precision: "f16" });
        const gpuF16 = await WebGPUUpscaler.create(modelF16, { device });
        const gpuOut16 = await gpuF16.upscaleRgba(pImg, pw, ph, { scale, tileSize: 32, overlap: 12 });
        diffF16 = maxAbsDiff(cpuOut, gpuOut16);
        gpuF16.destroy();
      }
      report.shippedParity.push({ id: entry.id, scale, skipMode: entry.skip_mode, maxDiffF32: diffF32, maxDiffF16: diffF16 });

      if (entry.id === "ArtCNN_R6F48_Clean") {
        const prec = hasF16 ? "f16" : "f32";
        const model = await loadModel(modelUrl, { precision: prec });
        const gpu = await WebGPUUpscaler.create(model, { device });
        const full = await gpu.upscaleRgba(img512, 512, 512, { scale, tileSize: 512 });
        const stitched = await gpu.upscaleRgba(img512, 512, 512, { scale, tileSize: 256 });
        report.tileStitch.push({ id: entry.id, precision: prec, maxDiff: maxAbsDiff(full, stitched) });

        // Odd tileSize=31 vs full-frame 96x80 exercises parX=1/parY=1 across both dense & D2S Winograd
        const oddTileImg = makePatternRgba(96, 80);
        const full96 = await gpu.upscaleRgba(oddTileImg, 96, 80, { scale, tileSize: 128 });
        const oddTiled96 = await gpu.upscaleRgba(oddTileImg, 96, 80, { scale, tileSize: 31 });
        report.tileStitch.push({ id: entry.id + " (tileSize=31)", precision: prec, maxDiff: maxAbsDiff(full96, oddTiled96) });
        gpu.destroy();
      }

      for (const prec of precisions) {
        const model = await loadModel(modelUrl, { precision: prec });
        const gpu = await WebGPUUpscaler.create(model, { device });

        await gpu.upscaleRgba(img512, 512, 512, { scale, tileSize: 256 });
        const t512 = [];
        for (let r = 0; r < 3; r++) {
          const t0 = performance.now();
          await gpu.upscaleRgba(img512, 512, 512, { scale, tileSize: 256 });
          t512.push(performance.now() - t0);
        }

        await gpu.upscaleRgba(img1024, 1024, 1024, { scale, tileSize: 256 });
        const t1024 = [];
        for (let r = 0; r < 3; r++) {
          const t0 = performance.now();
          await gpu.upscaleRgba(img1024, 1024, 1024, { scale, tileSize: 256 });
          t1024.push(performance.now() - t0);
        }

        report.shippedBenchmarks.push({
          id: entry.id,
          precision: prec,
          scale,
          skipMode: entry.skip_mode,
          ms512: Number(median(t512).toFixed(2)),
          ms1024: Number(median(t1024).toFixed(2)),
        });
        gpu.destroy();
      }
    }

    // 5. Edge-case parity: odd non-aligned dimensions (73x59, tiled), chained 4x, and no-subgroups fallback
    const oddW = 73, oddH = 59;
    const oddImg = makePatternRgba(oddW, oddH);
    for (const modelId of ["ArtCNN_C4F32_Clean", "ArtCNN_R6F48_Clean", "ArtCNN_C4F32_Clean_4x"]) {
      const entry = catalog.models.find((m) => m.id === modelId);
      if (!entry) continue;
      const modelUrl = "/models/" + entry.manifest;
      const scale = entry.scale || 2;
      const m32 = await loadModel(modelUrl, { precision: "f32" });
      const cpu = new CpuUpscaler(m32);
      const gpu32 = await WebGPUUpscaler.create(m32, { device });
      const cpuOut = cpu.upscaleRgba(oddImg, oddW, oddH, { scale, tileSize: 32 });
      const gpuOut = await gpu32.upscaleRgba(oddImg, oddW, oddH, { scale, tileSize: 32 });
      const d32 = maxAbsDiff(cpuOut, gpuOut);
      gpu32.destroy();
      let d16 = null;
      if (hasF16) {
        const m16 = await loadModel(modelUrl, { precision: "f16" });
        const gpu16 = await WebGPUUpscaler.create(m16, { device });
        const gpuOut16 = await gpu16.upscaleRgba(oddImg, oddW, oddH, { scale, tileSize: 32 });
        d16 = maxAbsDiff(cpuOut, gpuOut16);
        gpu16.destroy();
      }
      report.edgeCases.push({ name: modelId + " odd 73x59", maxDiffF32: d32, maxDiffF16: d16 });

      if (modelId === "ArtCNN_C4F32_Clean") {
        // Chained 4x on 2x model (exercises on-GPU midBuf + Pass-2 strip pipelining)
        const gpuChain = await WebGPUUpscaler.create(m32, { device });
        const cpu4x = cpu.upscaleRgba(oddImg, oddW, oddH, { scale: 4, tileSize: 40 });
        const gpu4x = await gpuChain.upscaleRgba(oddImg, oddW, oddH, { scale: 4, tileSize: 40 });
        report.edgeCases.push({ name: "ArtCNN_C4F32_Clean chained 4x (73x59)", maxDiffF32: maxAbsDiff(cpu4x, gpu4x), maxDiffF16: null });
        gpuChain.destroy();
      }
      cpu.destroy();
    }

    // No-subgroups fallback parity check (fresh adapter, device requested without "subgroups" feature)
    const noSubAdapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    const noSubDesc = {};
    if (hasF16 && noSubAdapter?.features.has("shader-f16")) noSubDesc.requiredFeatures = ["shader-f16"];
    const noSubDevice = await noSubAdapter.requestDevice(Object.keys(noSubDesc).length ? noSubDesc : undefined);
    const r6Entry = catalog.models.find((m) => m.id === "ArtCNN_R6F48_Clean");
    if (r6Entry) {
      const m32 = await loadModel("/models/" + r6Entry.manifest, { precision: "f32" });
      const cpu = new CpuUpscaler(m32);
      const gpuNoSub32 = await WebGPUUpscaler.create(m32, { device: noSubDevice });
      const cpuOut = cpu.upscaleRgba(pImg, pw, ph, { scale: 2, tileSize: 32, overlap: 12 });
      const gpuOut = await gpuNoSub32.upscaleRgba(pImg, pw, ph, { scale: 2, tileSize: 32, overlap: 12 });
      const d32 = maxAbsDiff(cpuOut, gpuOut);
      gpuNoSub32.destroy();
      let d16 = null;
      if (hasF16) {
        const m16 = await loadModel("/models/" + r6Entry.manifest, { precision: "f16" });
        const gpuNoSub16 = await WebGPUUpscaler.create(m16, { device: noSubDevice });
        const gpuOut16 = await gpuNoSub16.upscaleRgba(pImg, pw, ph, { scale: 2, tileSize: 32, overlap: 12 });
        d16 = maxAbsDiff(cpuOut, gpuOut16);
        gpuNoSub16.destroy();
      }
      cpu.destroy();
      report.edgeCases.push({ name: "ArtCNN_R6F48_Clean no-subgroups 16KB fallback", maxDiffF32: d32, maxDiffF16: d16 });
    }
    noSubDevice.destroy();

    // Zero-readback renderToCanvas runtime check (both 256B-aligned copyBufferToTexture and compute copy paths + invalid scale guard)
    const c4Entry = catalog.models.find((m) => m.id === "ArtCNN_C4F32_Clean");
    if (c4Entry) {
      const mCanvas = await loadModel("/models/" + c4Entry.manifest, { precision: hasF16 ? "f16" : "f32" });
      const gpuCanvas = await WebGPUUpscaler.create(mCanvas, { device });
      const canvas = document.createElement("canvas");
      const alignedSrc = new ImageData(makePatternRgba(64, 48), 64, 48);
      const rAligned = await gpuCanvas.renderToCanvas(alignedSrc, canvas, { scale: 2, tileSize: 32, split: 0.25 });
      if (rAligned.width !== 128 || rAligned.height !== 96 || canvas.width !== 128 || canvas.height !== 96) {
        throw new Error("renderToCanvas aligned dimensions mismatch");
      }
      const unalignedSrc = new ImageData(makePatternRgba(73, 59), 73, 59);
      const rUnaligned = await gpuCanvas.renderToCanvas(unalignedSrc, canvas, { scale: 2, tileSize: 32, split: 0 });
      if (rUnaligned.width !== 146 || rUnaligned.height !== 118 || canvas.width !== 146 || canvas.height !== 118) {
        throw new Error("renderToCanvas unaligned dimensions mismatch");
      }
      let rejectedBadScale = false;
      try {
        await gpuCanvas.renderToCanvas(alignedSrc, canvas, { scale: 3 });
      } catch (e) {
        rejectedBadScale = /Unsupported scale/.test(String(e?.message || e));
      }
      if (!rejectedBadScale) {
        throw new Error("renderToCanvas failed to reject unsupported scale=3");
      }
      // Mid-strip abort + immediate ring-buffer reuse check
      const ac = new AbortController();
      let aborted = false;
      try {
        await gpuCanvas.upscaleRgba(img512, 512, 512, { scale: 2, tileSize: 128, signal: ac.signal, onProgress: () => ac.abort() });
      } catch (e) {
        aborted = e?.name === "AbortError";
      }
      if (!aborted) throw new Error("Expected AbortError on mid-strip abort");
      const afterAbort = await gpuCanvas.upscaleRgba(pImg, pw, ph, { scale: 2, tileSize: 32, overlap: 12 });
      if (afterAbort.length !== pw * 2 * ph * 2 * 4) throw new Error("Post-abort reuse returned wrong size");
      gpuCanvas.destroy();
      report.edgeCases.push({ name: "renderToCanvas + mid-strip abort reuse", maxDiffF32: 0, maxDiffF16: 0 });
    }
  }

  await device.queue.onSubmittedWorkDone();
  if (uncapturedErrors.length) {
    throw new Error("WebGPU uncaptured errors: " + uncapturedErrors.join("; "));
  }
  device.destroy();
  report.ok = true;
} catch (err) {
  report.error = err?.stack || String(err);
}

await fetch("/report", {
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify(report),
});
</script>
</body>
</html>`;
}

export async function runBenchmark() {
  const bundleDir = fs.mkdtempSync(path.join(os.tmpdir(), "artcnn-webgpu-bench-"));
  const userDir = fs.mkdtempSync(path.join(os.tmpdir(), "artcnn-chromium-"));
  let server = null;
  let browser = null;

  try {
    generateBenchBundles(bundleDir);
    const html = buildBenchHtml();

    let resolveReport;
    const reportPromise = new Promise((r) => (resolveReport = r));

    server = http.createServer((req, res) => {
      const urlPath = (req.url || "/").split("?")[0];
      if (urlPath === "/report" && req.method === "POST") {
        let body = "";
        req.on("data", (d) => (body += d));
        req.on("end", () => {
          res.writeHead(200);
          res.end("ok");
          resolveReport(JSON.parse(body));
        });
        return;
      }
      if (urlPath === "/") {
        res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
        res.end(html);
        return;
      }
      if (urlPath.startsWith("/src/")) {
        const filePath = path.join(WEB_DIR, urlPath);
        if (fs.existsSync(filePath)) {
          res.writeHead(200, { "content-type": "application/javascript; charset=utf-8" });
          res.end(fs.readFileSync(filePath));
          return;
        }
      }
      if (urlPath.startsWith("/models/")) {
        const filePath = path.join(WEB_DIR, urlPath);
        if (fs.existsSync(filePath)) {
          const ct = filePath.endsWith(".json") ? "application/json" : "application/octet-stream";
          res.writeHead(200, { "content-type": ct });
          res.end(fs.readFileSync(filePath));
          return;
        }
      }
      if (urlPath.startsWith("/bundles/")) {
        const filePath = path.join(bundleDir, urlPath.slice("/bundles/".length));
        if (fs.existsSync(filePath)) {
          const ct = filePath.endsWith(".json") ? "application/json" : "application/octet-stream";
          res.writeHead(200, { "content-type": ct });
          res.end(fs.readFileSync(filePath));
          return;
        }
      }
      res.writeHead(404);
      res.end("Not found");
    });

    await new Promise((r) => server.listen(0, "127.0.0.1", r));
    const port = server.address().port;

    const chromiumPath = process.env.CHROMIUM_PATH || "/usr/bin/chromium";
    browser = spawn(
      chromiumPath,
      [
        "--headless=new",
        "--enable-unsafe-webgpu",
        "--enable-features=Vulkan",
        "--use-gl=angle",
        "--use-angle=vulkan",
        "--enable-gpu-rasterization",
        "--ignore-gpu-blocklist",
        `--user-data-dir=${userDir}`,
        "--no-first-run",
        "--disable-dev-shm-usage",
        `http://127.0.0.1:${port}/`,
      ],
      { stdio: ["ignore", "pipe", "pipe"] },
    );

    let stderr = "";
    browser.stderr.on("data", (d) => (stderr += d));

    let timeoutId;
    const report = await Promise.race([
      reportPromise,
      new Promise((_, reject) => {
        timeoutId = setTimeout(
          () => reject(new Error(`Benchmark timed out after 120s. stderr: ${stderr.slice(-600)}`)),
          120000,
        );
        timeoutId.unref?.();
      }),
    ]).finally(() => clearTimeout(timeoutId));

    if (!report.ok) {
      throw new Error(`WebGPU benchmark failed: ${report.error}`);
    }

    console.log("WebGPU Adapter:", JSON.stringify(report.adapter));
    console.log("\nCPU vs WebGPU Parity (64x48, tileSize=32, overlap=12):");
    for (const p of report.parity) {
      console.log(`  ${p.id.padEnd(22)} f32_max_lsb=${p.maxDiffF32}  f16_max_lsb=${p.maxDiffF16}`);
      if (p.maxDiffF32 > 1) {
        throw new Error(`WebGPU f32 parity failed for ${p.id}: maxDiff=${p.maxDiffF32} > 1`);
      }
      if (p.maxDiffF16 !== null && p.maxDiffF16 > 2) {
        throw new Error(`WebGPU f16 parity failed for ${p.id}: maxDiff=${p.maxDiffF16} > 2`);
      }
    }

    console.log("\nOn-GPU Tile Stitching Parity (512x512, tileSize=256 vs full 512):");
    for (const t of report.tileStitch) {
      console.log(`  ${t.id.padEnd(22)} (${t.precision}) max_lsb=${t.maxDiff}`);
      if (t.maxDiff > 0) {
        throw new Error(`On-GPU tile stitching diverged for ${t.id}: maxDiff=${t.maxDiff}`);
      }
    }

    console.log("\nWebGPU Wall-Clock Latency (median of 3 runs, tileSize=256):");
    console.log("  Model                  Prec   512x512 (ms)   1024x1024 (ms)");
    console.log("  -----------------------------------------------------------");
    for (const b of report.benchmarks) {
      console.log(
        `  ${b.id.padEnd(22)} ${b.precision.padEnd(5)}  ${String(b.ms512).padStart(10)} ms  ${String(b.ms1024).padStart(12)} ms`,
      );
    }

    if (report.shippedParity?.length) {
      console.log("\nShipped Bundle CPU vs WebGPU Parity (64x48, tileSize=32, overlap=12):");
      for (const p of report.shippedParity) {
        console.log(`  ${p.id.padEnd(24)} (${p.scale}x, ${p.skipMode.padEnd(11)}) f32_max_lsb=${p.maxDiffF32}  f16_max_lsb=${p.maxDiffF16}`);
        if (p.maxDiffF32 > 1) {
          throw new Error(`Shipped WebGPU f32 parity failed for ${p.id}: maxDiff=${p.maxDiffF32} > 1`);
        }
        if (p.maxDiffF16 !== null && p.maxDiffF16 > 2) {
          throw new Error(`Shipped WebGPU f16 parity failed for ${p.id}: maxDiff=${p.maxDiffF16} > 2`);
        }
      }
    }

    if (report.shippedBenchmarks?.length) {
      console.log("\nShipped Bundle WebGPU Wall-Clock Latency (median of 3 runs, tileSize=256):");
      console.log("  Model                    Prec   512x512 (ms)   1024x1024 (ms)");
      console.log("  -------------------------------------------------------------");
      for (const b of report.shippedBenchmarks) {
        console.log(
          `  ${b.id.padEnd(24)} ${b.precision.padEnd(5)}  ${String(b.ms512).padStart(10)} ms  ${String(b.ms1024).padStart(12)} ms`,
        );
      }
    }

    if (report.edgeCases?.length) {
      console.log("\nEdge-Case Parity (odd dimensions, chained 4x, no-subgroups 16KB fallback):");
      for (const e of report.edgeCases) {
        console.log(`  ${e.name.padEnd(46)} f32_max_lsb=${e.maxDiffF32}  f16_max_lsb=${e.maxDiffF16}`);
        if (e.maxDiffF32 > 1) {
          throw new Error(`Edge-case f32 parity failed for ${e.name}: maxDiff=${e.maxDiffF32} > 1`);
        }
        if (e.maxDiffF16 !== null && e.maxDiffF16 > 2) {
          throw new Error(`Edge-case f16 parity failed for ${e.name}: maxDiff=${e.maxDiffF16} > 2`);
        }
      }
    }

    return report;
  } finally {
    if (browser && browser.exitCode === null) {
      browser.kill("SIGTERM");
      await Promise.race([
        new Promise((r) => browser.once("close", r)),
        new Promise((r) => setTimeout(() => { browser.kill("SIGKILL"); r(); }, 1500)),
      ]);
    }
    server?.closeAllConnections?.();
    server?.close();
    fs.rmSync(bundleDir, { recursive: true, force: true });
    fs.rmSync(userDir, { recursive: true, force: true });
  }
}

if (!process.env.NODE_TEST_CONTEXT && process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  runBenchmark().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
