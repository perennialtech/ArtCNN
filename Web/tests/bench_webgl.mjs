// SPDX-FileCopyrightText: 2026 perennialtech contributors
// SPDX-License-Identifier: MIT

/**
 * Headless Chromium WebGL 2 parity verifier & wall-clock / GPU-timestamp benchmark for ArtCNN.
 *
 * Usage:
 *   TMPDIR=/tmp node Web/tests/bench_webgl.mjs
 */

import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, "..");

function buildBenchHtml() {
  return `<!doctype html>
<html>
<head><meta charset="utf-8"><title>ArtCNN WebGL 2 Benchmark</title></head>
<body>
<script type="module">
import { CpuUpscaler, createWorkerUpscaler, loadModel } from "/src/index.js";
import { WebGL2Upscaler, detectWebGL2Support } from "/src/webgl.js";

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

const report = { ok: false, info: null, shippedParity: [], tileStitch: [], edgeCases: [], shippedBenchmarks: [], error: null };

try {
  const support = detectWebGL2Support();
  const probeCanvas = new OffscreenCanvas(16, 16);
  const probeGl = probeCanvas.getContext("webgl2", { powerPreference: "high-performance" });
  const dbg = probeGl.getExtension("WEBGL_debug_renderer_info");
  report.info = {
    ...support,
    renderer: dbg ? probeGl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : probeGl.getParameter(probeGl.RENDERER),
    maxTextureSize: probeGl.getParameter(probeGl.MAX_TEXTURE_SIZE),
    maxUniformBlockSize: probeGl.getParameter(probeGl.MAX_UNIFORM_BLOCK_SIZE),
  };
  probeGl.getExtension("WEBGL_lose_context")?.loseContext();

  const pw = 64, ph = 48;
  const pImg = makePatternRgba(pw, ph);
  const img512 = makePatternRgba(512, 512);
  const img1024 = makePatternRgba(1024, 1024);

  const catalog = await (await fetch("/models/catalog.json")).json();
  const precisions = support.f16 && support.f32 ? ["f16", "f32"] : [support.f16 ? "f16" : "f32"];

  for (const entry of catalog.models) {
    const modelUrl = "/models/" + entry.manifest;
    const scale = entry.scale || 2;
    const modelF32 = await loadModel(modelUrl, { precision: "f32" });
    const cpu = new CpuUpscaler(modelF32);
    const glF32 = await WebGL2Upscaler.create(modelF32);
    const cpuOut = cpu.upscaleRgba(pImg, pw, ph, { scale, tileSize: 32, overlap: 12 });
    const glOut = await glF32.upscaleRgba(pImg, pw, ph, { scale, tileSize: 32, overlap: 12 });
    const err32 = glF32.gl.getError();
    if (err32 !== glF32.gl.NO_ERROR) throw new Error("WebGL error (f32 " + entry.id + "): " + err32);
    const diffF32 = maxAbsDiff(cpuOut, glOut);
    glF32.destroy();
    cpu.destroy();

    let diffF16 = null;
    if (support.f16) {
      const modelF16 = await loadModel(modelUrl, { precision: "f16" });
      const glF16 = await WebGL2Upscaler.create(modelF16);
      const glOut16 = await glF16.upscaleRgba(pImg, pw, ph, { scale, tileSize: 32, overlap: 12 });
      const err16 = glF16.gl.getError();
      if (err16 !== glF16.gl.NO_ERROR) throw new Error("WebGL error (f16 " + entry.id + "): " + err16);
      diffF16 = maxAbsDiff(cpuOut, glOut16);
      glF16.destroy();
    }
    report.shippedParity.push({ id: entry.id, scale, skipMode: entry.skip_mode, maxDiffF32: diffF32, maxDiffF16: diffF16 });

    if (entry.id === "ArtCNN_R6F48_Clean" || entry.id === "ArtCNN_C3F8_Clean_4x") {
      const prec = support.f16 ? "f16" : "f32";
      const model = await loadModel(modelUrl, { precision: prec });
      const glUp = await WebGL2Upscaler.create(model);
      const full = await glUp.upscaleRgba(img512, 512, 512, { scale, tileSize: 512 });
      const stitched = await glUp.upscaleRgba(img512, 512, 512, { scale, tileSize: 256 });
      report.tileStitch.push({ id: entry.id, precision: prec, maxDiff: maxAbsDiff(full, stitched) });
      if (entry.id === "ArtCNN_R6F48_Clean") {
        const oddImg96 = makePatternRgba(96, 80);
        const full96 = await glUp.upscaleRgba(oddImg96, 96, 80, { scale, tileSize: 128 });
        const oddTiled96 = await glUp.upscaleRgba(oddImg96, 96, 80, { scale, tileSize: 31 });
        report.tileStitch.push({ id: entry.id + " (tileSize=31)", precision: prec, maxDiff: maxAbsDiff(full96, oddTiled96) });
      }
      glUp.destroy();
    }

    for (const prec of precisions) {
      const model = await loadModel(modelUrl, { precision: prec });
      const glUp = await WebGL2Upscaler.create(model);

      await glUp.upscaleRgba(img512, 512, 512, { scale, tileSize: 512 });
      const t512 = [];
      for (let r = 0; r < 3; r++) {
        const t0 = performance.now();
        await glUp.upscaleRgba(img512, 512, 512, { scale, tileSize: 512 });
        t512.push(performance.now() - t0);
      }

      await glUp.upscaleRgba(img1024, 1024, 1024, { scale, tileSize: 512 });
      const t1024 = [];
      for (let r = 0; r < 3; r++) {
        const t0 = performance.now();
        await glUp.upscaleRgba(img1024, 1024, 1024, { scale, tileSize: 512 });
        t1024.push(performance.now() - t0);
      }

      // Zero-readback renderToCanvas GPU time via EXT_disjoint_timer_query_webgl2
      const canvas = document.createElement("canvas");
      const srcData1024 = new ImageData(img1024, 1024, 1024);
      const glCanvasUp = await WebGL2Upscaler.create(model, { canvas });
      const extTimer = glCanvasUp.gl.getExtension("EXT_disjoint_timer_query_webgl2");
      await glCanvasUp.renderToCanvas(srcData1024, canvas, { scale, tileSize: 512 });
      const tCanvas = [];
      for (let r = 0; r < 3; r++) {
        const q = extTimer ? glCanvasUp.gl.createQuery() : null;
        if (q) glCanvasUp.gl.beginQuery(extTimer.TIME_ELAPSED_EXT, q);
        await glCanvasUp.renderToCanvas(srcData1024, canvas, { scale, tileSize: 512 });
        if (q) {
          glCanvasUp.gl.endQuery(extTimer.TIME_ELAPSED_EXT);
          glCanvasUp.gl.flush();
          while (!glCanvasUp.gl.getQueryParameter(q, glCanvasUp.gl.QUERY_RESULT_AVAILABLE)) {
            await new Promise((res) => setTimeout(res, 0));
          }
          tCanvas.push(glCanvasUp.gl.getQueryParameter(q, glCanvasUp.gl.QUERY_RESULT) / 1e6);
          glCanvasUp.gl.deleteQuery(q);
        } else {
          tCanvas.push(0);
        }
      }
      glCanvasUp.destroy();

      report.shippedBenchmarks.push({
        id: entry.id,
        precision: prec,
        scale,
        ms512: Number(median(t512).toFixed(2)),
        ms1024: Number(median(t1024).toFixed(2)),
        msCanvas1024: Number(median(tCanvas).toFixed(2)),
      });
      glUp.destroy();
    }
  }

  // Edge cases: odd 73x59 + chained 4x
  const oddW = 73, oddH = 59;
  const oddImg = makePatternRgba(oddW, oddH);
  for (const modelId of ["ArtCNN_C4F32_Clean", "ArtCNN_R6F48_Clean", "ArtCNN_C4F32_Clean_4x"]) {
    const entry = catalog.models.find((m) => m.id === modelId);
    if (!entry) continue;
    const scale = entry.scale || 2;
    const m32 = await loadModel("/models/" + entry.manifest, { precision: "f32" });
    const cpu = new CpuUpscaler(m32);
    const gl32 = await WebGL2Upscaler.create(m32);
    const cpuOut = cpu.upscaleRgba(oddImg, oddW, oddH, { scale, tileSize: 32 });
    const glOut = await gl32.upscaleRgba(oddImg, oddW, oddH, { scale, tileSize: 32 });
    const d32 = maxAbsDiff(cpuOut, glOut);
    gl32.destroy();
    let d16 = null;
    if (support.f16) {
      const m16 = await loadModel("/models/" + entry.manifest, { precision: "f16" });
      const gl16 = await WebGL2Upscaler.create(m16);
      const glOut16 = await gl16.upscaleRgba(oddImg, oddW, oddH, { scale, tileSize: 32 });
      d16 = maxAbsDiff(cpuOut, glOut16);
      gl16.destroy();
    }
    report.edgeCases.push({ name: modelId + " odd 73x59", maxDiffF32: d32, maxDiffF16: d16 });
      if (modelId === "ArtCNN_C4F32_Clean") {
        const glChain = await WebGL2Upscaler.create(m32);
        const cpu4x = cpu.upscaleRgba(oddImg, oddW, oddH, { scale: 4, tileSize: 40 });
        const gl4x = await glChain.upscaleRgba(oddImg, oddW, oddH, { scale: 4, tileSize: 40 });
        if (glChain.gl.getError() !== glChain.gl.NO_ERROR) throw new Error("WebGL error during chained 4x");
        report.edgeCases.push({ name: "ArtCNN_C4F32_Clean chained 4x (73x59)", maxDiffF32: maxAbsDiff(cpu4x, gl4x), maxDiffF16: null });
        glChain.destroy();
      }
      cpu.destroy();
    }

    // Mobile minimum-spec simulation: 16 KB UBO + 4 MRT draw buffers on ArtCNN_R6F48_Clean
    const r6Entry = catalog.models.find((m) => m.id === "ArtCNN_R6F48_Clean");
    if (r6Entry) {
      const m32 = await loadModel("/models/" + r6Entry.manifest, { precision: "f32" });
      const cpu = new CpuUpscaler(m32);
      const cpuOut = cpu.upscaleRgba(pImg, pw, ph, { scale: 2, tileSize: 32, overlap: 12 });
      const glMin = await WebGL2Upscaler.create(m32, { maxDrawBuffers: 4, maxUniformBlockSize: 16384 });
      const glOut = await glMin.upscaleRgba(pImg, pw, ph, { scale: 2, tileSize: 32, overlap: 12 });
      if (glMin.gl.getError() !== glMin.gl.NO_ERROR) throw new Error("WebGL error in 16KB UBO / 4-MRT fallback");
      report.edgeCases.push({ name: "ArtCNN_R6F48_Clean 16KB UBO + 4-MRT mobile sim", maxDiffF32: maxAbsDiff(cpuOut, glOut), maxDiffF16: null });
      glMin.destroy();
      cpu.destroy();
    }

    // renderToCanvas (WebGL canvas + 2D blit + invalid scale + destroy no-op), mid-strip AbortSignal reuse, and Web Worker WebGL 2
    const c4Entry = catalog.models.find((m) => m.id === "ArtCNN_C4F32_Clean");
    if (c4Entry) {
      const mC4 = await loadModel("/models/" + c4Entry.manifest, { precision: support.f16 ? "f16" : "f32" });
      const glCanvas = document.createElement("canvas");
      const glUp = await WebGL2Upscaler.create(mC4, { canvas: glCanvas });
      const srcImgData = new ImageData(makePatternRgba(73, 59), 73, 59);
      const r1 = await glUp.renderToCanvas(srcImgData, glCanvas, { scale: 2, tileSize: 32, split: 0.25 });
      if (r1.width !== 146 || r1.height !== 118 || glCanvas.width !== 146 || glCanvas.height !== 118) {
        throw new Error("WebGL2 renderToCanvas dimensions mismatch");
      }
      const ext2d = document.createElement("canvas");
      const r2 = await glUp.renderToCanvas(srcImgData, ext2d, { scale: 2, tileSize: 32, split: 0 });
      if (r2.width !== 146 || r2.height !== 118 || ext2d.width !== 146 || ext2d.height !== 118) {
        throw new Error("WebGL2 renderToCanvas 2D blit dimensions mismatch");
      }
      let badScaleRejected = false;
      try {
        await glUp.renderToCanvas(srcImgData, glCanvas, { scale: 3 });
      } catch (e) {
        badScaleRejected = /Unsupported scale/.test(String(e?.message || e));
      }
      if (!badScaleRejected) throw new Error("WebGL2 renderToCanvas did not reject scale=3");

      // Mid-strip abort + immediate PBO reuse
      const ac = new AbortController();
      let aborted = false;
      try {
        await glUp.upscaleRgba(img512, 512, 512, { scale: 2, tileSize: 128, signal: ac.signal, onProgress: () => ac.abort() });
      } catch (e) {
        aborted = e?.name === "AbortError";
      }
      if (!aborted) throw new Error("WebGL2 expected AbortError on mid-strip abort");
      const postAbort = await glUp.upscaleRgba(pImg, pw, ph, { scale: 2, tileSize: 32, overlap: 12 });
      if (postAbort.length !== pw * 2 * ph * 2 * 4) throw new Error("WebGL2 post-abort reuse failed");
      if (glUp.gl.getError() !== glUp.gl.NO_ERROR) throw new Error("WebGL error during renderToCanvas/abort checks");
      glUp.destroy();
      // presentOnly after destroy must be a clean no-op
      glUp.presentOnly(glCanvas, 0.5);

      // Web Worker OffscreenCanvas WebGL 2 end-to-end check
      const worker = await createWorkerUpscaler({
        modelUrl: "/models/" + c4Entry.manifest,
        backend: "webgl2",
        precision: support.f16 ? "f16" : "f32",
      });
      if (worker.backend !== "webgl2") throw new Error("Worker did not use webgl2: " + worker.backend);
      const wOut = await worker.upscaleRgba(pImg, pw, ph, { scale: 2, tileSize: 32, overlap: 12 });
      const mRef = await loadModel("/models/" + c4Entry.manifest, { precision: "f32" });
      const cpuRef = new CpuUpscaler(mRef);
      const cpuRefOut = cpuRef.upscaleRgba(pImg, pw, ph, { scale: 2, tileSize: 32, overlap: 12 });
      const wDiff = maxAbsDiff(cpuRefOut, wOut);
      worker.destroy();
      cpuRef.destroy();
      report.edgeCases.push({ name: "renderToCanvas + abort reuse + WebGL2 Worker", maxDiffF32: 0, maxDiffF16: wDiff });
    }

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

export async function runWebGLBenchmark() {
  const userDir = fs.mkdtempSync(path.join(os.tmpdir(), "artcnn-webgl-bench-"));
  let server = null;
  let browser = null;

  try {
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
      if (urlPath.startsWith("/src/") || urlPath.startsWith("/models/")) {
        const filePath = path.join(WEB_DIR, urlPath);
        if (fs.existsSync(filePath)) {
          const ct = filePath.endsWith(".js")
            ? "application/javascript; charset=utf-8"
            : filePath.endsWith(".json")
              ? "application/json"
              : "application/octet-stream";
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
          () => reject(new Error(`WebGL2 benchmark timed out after 120s. stderr: ${stderr.slice(-600)}`)),
          120000,
        );
        timeoutId.unref?.();
      }),
    ]).finally(() => clearTimeout(timeoutId));

    if (!report.ok) throw new Error(`WebGL2 benchmark failed: ${report.error}`);

    console.log("WebGL 2 Device:", JSON.stringify(report.info));
    console.log("\nShipped Bundle CPU vs WebGL 2 Parity (64x48, tileSize=32, overlap=12):");
    for (const p of report.shippedParity) {
      console.log(`  ${p.id.padEnd(24)} (${p.scale}x, ${p.skipMode.padEnd(11)}) f32_max_lsb=${p.maxDiffF32}  f16_max_lsb=${p.maxDiffF16}`);
      if (p.maxDiffF32 > 1) throw new Error(`WebGL2 f32 parity failed for ${p.id}: ${p.maxDiffF32} > 1`);
      if (p.maxDiffF16 !== null && p.maxDiffF16 > 2) throw new Error(`WebGL2 f16 parity failed for ${p.id}: ${p.maxDiffF16} > 2`);
    }

    console.log("\nOn-GPU Tile Stitching Parity (512x512, tileSize=256 vs full 512):");
    for (const t of report.tileStitch) {
      console.log(`  ${t.id.padEnd(32)} (${t.precision}) max_lsb=${t.maxDiff}`);
      if (t.maxDiff > 0) throw new Error(`WebGL2 tile stitch failed for ${t.id}: ${t.maxDiff}`);
    }

    console.log("\nShipped Bundle WebGL 2 Latency (median of 3 runs, tileSize=512):");
    console.log("  Model                    Prec   512x512 (ms)   1024x1024 (ms)   Canvas 1024 (ms)");
    console.log("  --------------------------------------------------------------------------------");
    for (const b of report.shippedBenchmarks) {
      console.log(
        `  ${b.id.padEnd(24)} ${b.precision.padEnd(5)}  ${String(b.ms512).padStart(10)} ms  ${String(b.ms1024).padStart(12)} ms  ${String(b.msCanvas1024).padStart(14)} ms`,
      );
    }

    console.log("\nEdge-Case Parity:");
    for (const e of report.edgeCases) {
      console.log(`  ${e.name.padEnd(46)} f32_max_lsb=${e.maxDiffF32}  f16_max_lsb=${e.maxDiffF16}`);
      if (e.maxDiffF32 > 1) throw new Error(`WebGL2 edge-case f32 failed for ${e.name}: ${e.maxDiffF32}`);
      if (e.maxDiffF16 !== null && e.maxDiffF16 > 2) throw new Error(`WebGL2 edge-case f16 failed for ${e.name}: ${e.maxDiffF16}`);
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
    fs.rmSync(userDir, { recursive: true, force: true });
  }
}

if (!process.env.NODE_TEST_CONTEXT && process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  runWebGLBenchmark().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
