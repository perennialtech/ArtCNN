// SPDX-FileCopyrightText: 2026 perennialtech contributors
// SPDX-License-Identifier: MIT

/**
 * Zero-dependency Float32Array CPU fallback for clean-still RGB ArtCNN bundles.
 * Uses the exact same planar-vec4 packed weights, 2x/4x PixelShuffle,
 * bilinear/Catmull-Rom input skip, and overlap tiling as WebGPU.
 */

import {
  bilinearUpscalePlane,
  catmullRomUpscalePlane,
  clamp01,
  float16ToFloat32,
  rgbaToPlanarRgb,
} from "./color.js";
import { planTiles } from "./tiling.js";

function applyActivation(v, activation, leakySlope, preluSlope = null) {
  if (activation === "relu") return v > 0 ? v : 0;
  if (activation === "leaky_relu") return v > 0 ? v : v * leakySlope;
  if (activation === "prelu" && preluSlope !== null) return v > 0 ? v : v * preluSlope;
  return v;
}

function convIn3(rPlane, gPlane, bPlane, width, height, params, cOutV4, activation, leakySlope, preluSlopes = null) {
  const plane = width * height;
  const out = new Float32Array(cOutV4 * plane * 4);
  const wStart = cOutV4 * 4;
  for (let p = 0; p < cOutV4; p++) {
    const b0 = params[p * 4];
    const b1 = params[p * 4 + 1];
    const b2 = params[p * 4 + 2];
    const b3 = params[p * 4 + 3];
    const pW = wStart + p * 27 * 4;
    const outPlane = p * plane * 4;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        let a0 = b0, a1 = b1, a2 = b2, a3 = b3;
        for (let ky = 0; ky < 3; ky++) {
          const sy = y + ky - 1;
          if (sy < 0 || sy >= height) continue;
          const row = sy * width;
          for (let kx = 0; kx < 3; kx++) {
            const sx = x + kx - 1;
            if (sx < 0 || sx >= width) continue;
            const pix = row + sx;
            const vr = rPlane[pix];
            const vg = gPlane[pix];
            const vb = bPlane[pix];
            const wOff = pW + (ky * 3 + kx) * 12;
            a0 += params[wOff] * vr + params[wOff + 4] * vg + params[wOff + 8] * vb;
            a1 += params[wOff + 1] * vr + params[wOff + 5] * vg + params[wOff + 9] * vb;
            a2 += params[wOff + 2] * vr + params[wOff + 6] * vg + params[wOff + 10] * vb;
            a3 += params[wOff + 3] * vr + params[wOff + 7] * vg + params[wOff + 11] * vb;
          }
        }
        const o = outPlane + (y * width + x) * 4;
        out[o] = applyActivation(a0, activation, leakySlope, preluSlopes ? preluSlopes[p * 4] : null);
        out[o + 1] = applyActivation(a1, activation, leakySlope, preluSlopes ? preluSlopes[p * 4 + 1] : null);
        out[o + 2] = applyActivation(a2, activation, leakySlope, preluSlopes ? preluSlopes[p * 4 + 2] : null);
        out[o + 3] = applyActivation(a3, activation, leakySlope, preluSlopes ? preluSlopes[p * 4 + 3] : null);
      }
    }
  }
  return out;
}

function mat4MulAdd(acc, params, mOff, v0, v1, v2, v3) {
  acc[0] += params[mOff] * v0 + params[mOff + 4] * v1 + params[mOff + 8] * v2 + params[mOff + 12] * v3;
  acc[1] += params[mOff + 1] * v0 + params[mOff + 5] * v1 + params[mOff + 9] * v2 + params[mOff + 13] * v3;
  acc[2] += params[mOff + 2] * v0 + params[mOff + 6] * v1 + params[mOff + 10] * v2 + params[mOff + 14] * v3;
  acc[3] += params[mOff + 3] * v0 + params[mOff + 7] * v1 + params[mOff + 11] * v2 + params[mOff + 15] * v3;
}

function convDense(inp, width, height, params, cInV4, cOutV4, activation, leakySlope, preluSlopes = null, resBuf = null) {
  const plane = width * height;
  const out = new Float32Array(cOutV4 * plane * 4);
  const wStart = cOutV4 * 4;
  const acc = new Float32Array(4);
  for (let p = 0; p < cOutV4; p++) {
    const b0 = params[p * 4], b1 = params[p * 4 + 1], b2 = params[p * 4 + 2], b3 = params[p * 4 + 3];
    const pBase = wStart + p * cInV4 * 144;
    const outPlane = p * plane * 4;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        acc[0] = b0; acc[1] = b1; acc[2] = b2; acc[3] = b3;
        for (let z = 0; z < cInV4; z++) {
          const zPlane = z * plane * 4;
          const zBase = pBase + z * 144;
          for (let ky = 0; ky < 3; ky++) {
            const sy = y + ky - 1;
            if (sy < 0 || sy >= height) continue;
            const row = zPlane + sy * width * 4;
            for (let kx = 0; kx < 3; kx++) {
              const sx = x + kx - 1;
              if (sx < 0 || sx >= width) continue;
              const i = row + sx * 4;
              mat4MulAdd(acc, params, zBase + (ky * 3 + kx) * 16, inp[i], inp[i + 1], inp[i + 2], inp[i + 3]);
            }
          }
        }
        const o = outPlane + (y * width + x) * 4;
        if (resBuf) {
          acc[0] += resBuf[o];
          acc[1] += resBuf[o + 1];
          acc[2] += resBuf[o + 2];
          acc[3] += resBuf[o + 3];
        }
        out[o] = applyActivation(acc[0], activation, leakySlope, preluSlopes ? preluSlopes[p * 4] : null);
        out[o + 1] = applyActivation(acc[1], activation, leakySlope, preluSlopes ? preluSlopes[p * 4 + 1] : null);
        out[o + 2] = applyActivation(acc[2], activation, leakySlope, preluSlopes ? preluSlopes[p * 4 + 2] : null);
        out[o + 3] = applyActivation(acc[3], activation, leakySlope, preluSlopes ? preluSlopes[p * 4 + 3] : null);
      }
    }
  }
  return out;
}

function cropRgba(rgba, width, sx, sy, sw, sh) {
  const out = new Uint8ClampedArray(sw * sh * 4);
  for (let y = 0; y < sh; y++) {
    const srcOff = ((sy + y) * width + sx) * 4;
    out.set(rgba.subarray(srcOff, srcOff + sw * 4), y * sw * 4);
  }
  return out;
}

function copyTileOutput(tileOut, tileW, dst, dstW, validX, validY, validW, validH, dstX, dstY, scale) {
  const tOutW = tileW * scale;
  const dOutW = dstW * scale;
  const vx = validX * scale;
  const vy = validY * scale;
  const vw = validW * scale;
  const vh = validH * scale;
  const dx = dstX * scale;
  const dy = dstY * scale;
  for (let y = 0; y < vh; y++) {
    const srcOff = ((vy + y) * tOutW + vx) * 4;
    const dstOff = ((dy + y) * dOutW + dx) * 4;
    dst.set(tileOut.subarray(srcOff, srcOff + vw * 4), dstOff);
  }
}

function sourceToImageData(source) {
  if (source instanceof ImageData) return source;
  const w = source.naturalWidth || source.width;
  const h = source.naturalHeight || source.height;
  const canvas = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(w, h) : document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(source, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h);
}

export class CpuUpscaler {
  constructor(model) {
    this.backend = "cpu";
    this.precision = model.precision === "f16" ? "f16" : "f32";
    this.model = model;
    const isF16 = this.precision === "f16";
    this._layerWeights = model.manifest.layers.map((layer) => {
      if (isF16) {
        const u16 = new Uint16Array(
          model.weights.buffer,
          model.weights.byteOffset + layer.byte_offset_f16,
          layer.byte_length_f16 / 2,
        );
        return float16ToFloat32(u16);
      }
      return new Float32Array(
        model.weights.buffer,
        model.weights.byteOffset + layer.byte_offset,
        layer.byte_length / 4,
      );
    });
  }

  /**
   * Run a single-pass forward inference on Float32 planar RGB [0, 1] -> Float32 planar RGB (unclamped).
   * Matches PyTorch ArtCNNRGB.forward() directly for parity checks.
   */
  upscalePlanarRgbFloat(r, g, b, width, height) {
    const { manifest } = this.model;
    const layers = manifest.layers;
    const modelScale = manifest.scale || 2;
    const skipMode = manifest.skip_mode || "bilinear";
    let skip = null;
    let cur = null;
    let resAnchor = null;

    for (let i = 0; i < layers.length; i++) {
      const layer = layers[i];
      const params = this._layerWeights[i];
      if (layer.role === "entry") {
        skip = convIn3(
          r,
          g,
          b,
          width,
          height,
          params,
          layer.c_out / 4,
          layer.activation,
          manifest.leaky_slope,
          layer.prelu_slopes ?? null,
        );
        cur = skip;
      } else if (layer.role === "res_conv1") {
        resAnchor = cur;
        cur = convDense(
          cur,
          width,
          height,
          params,
          layer.c_in / 4,
          layer.c_out / 4,
          layer.activation,
          manifest.leaky_slope,
          layer.prelu_slopes ?? null,
        );
      } else if (layer.role === "res_conv2") {
        cur = convDense(
          cur,
          width,
          height,
          params,
          layer.c_in / 4,
          layer.c_out / 4,
          layer.activation,
          manifest.leaky_slope,
          layer.prelu_slopes ?? null,
          resAnchor,
        );
      } else if (layer.role === "features_d2s") {
        const added = new Float32Array(cur.length);
        for (let j = 0; j < cur.length; j++) added[j] = cur[j] + skip[j];

        const outV4 = (3 * modelScale * modelScale) / 4; // 3 for 2x, 12 for 4x
        const feats = convDense(added, width, height, params, layer.c_in / 4, outV4, "none", 0);
        const outW = width * modelScale;
        const outH = height * modelScale;
        const planeIn = width * height;
        const planeStride = planeIn * 4;
        const useSkip = Boolean(manifest.input_skip);
        const skipFn = skipMode === "catmull_rom" ? catmullRomUpscalePlane : bilinearUpscalePlane;
        const baseR = useSkip ? skipFn(r, width, height, modelScale) : null;
        const baseG = useSkip ? skipFn(g, width, height, modelScale) : null;
        const baseB = useSkip ? skipFn(b, width, height, modelScale) : null;

        const outR = new Float32Array(outW * outH);
        const outG = new Float32Array(outW * outH);
        const outB = new Float32Array(outW * outH);

        if (modelScale === 2) {
          const gOff = planeStride;
          const bOff = planeStride * 2;
          for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
              const p = (y * width + x) * 4;
              const ox = x * 2;
              const oy = y * 2;
              const dst0 = oy * outW + ox;
              const dst1 = dst0 + 1;
              const dst2 = (oy + 1) * outW + ox;
              const dst3 = dst2 + 1;
              outR[dst0] = feats[p] + (useSkip ? baseR[dst0] : 0);
              outG[dst0] = feats[gOff + p] + (useSkip ? baseG[dst0] : 0);
              outB[dst0] = feats[bOff + p] + (useSkip ? baseB[dst0] : 0);

              outR[dst1] = feats[p + 1] + (useSkip ? baseR[dst1] : 0);
              outG[dst1] = feats[gOff + p + 1] + (useSkip ? baseG[dst1] : 0);
              outB[dst1] = feats[bOff + p + 1] + (useSkip ? baseB[dst1] : 0);

              outR[dst2] = feats[p + 2] + (useSkip ? baseR[dst2] : 0);
              outG[dst2] = feats[gOff + p + 2] + (useSkip ? baseG[dst2] : 0);
              outB[dst2] = feats[bOff + p + 2] + (useSkip ? baseB[dst2] : 0);

              outR[dst3] = feats[p + 3] + (useSkip ? baseR[dst3] : 0);
              outG[dst3] = feats[gOff + p + 3] + (useSkip ? baseG[dst3] : 0);
              outB[dst3] = feats[bOff + p + 3] + (useSkip ? baseB[dst3] : 0);
            }
          }
        } else {
          // scale === 4: planes 0..3 = R rows 0..3, planes 4..7 = G rows 0..3, planes 8..11 = B rows 0..3
          for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
              const p = (y * width + x) * 4;
              const ox = x * 4;
              const oy = y * 4;
              for (let dy = 0; dy < 4; dy++) {
                const rOff = dy * planeStride + p;
                const gOff = (4 + dy) * planeStride + p;
                const bOff = (8 + dy) * planeStride + p;
                const dstRow = (oy + dy) * outW + ox;
                for (let dx = 0; dx < 4; dx++) {
                  const dst = dstRow + dx;
                  outR[dst] = feats[rOff + dx] + (useSkip ? baseR[dst] : 0);
                  outG[dst] = feats[gOff + dx] + (useSkip ? baseG[dst] : 0);
                  outB[dst] = feats[bOff + dx] + (useSkip ? baseB[dst] : 0);
                }
              }
            }
          }
        }
        return { r: outR, g: outG, b: outB, width: outW, height: outH };
      } else {
        cur = convDense(
          cur,
          width,
          height,
          params,
          layer.c_in / 4,
          layer.c_out / 4,
          layer.activation,
          manifest.leaky_slope,
          layer.prelu_slopes ?? null,
        );
      }
    }
    throw new Error("Model manifest is missing features_d2s layer.");
  }

  _upscaleTileRgba(rgba, width, height) {
    const { manifest } = this.model;
    const modelScale = manifest.scale || 2;
    const skipMode = manifest.skip_mode || "bilinear";
    const { r, g, b } = rgbaToPlanarRgb(rgba, width, height);
    const { r: outR, g: outG, b: outB, width: outW, height: outH } = this.upscalePlanarRgbFloat(r, g, b, width, height);

    const n = width * height;
    const aPlane = new Float32Array(n);
    for (let i = 0, p = 3; i < n; i++, p += 4) {
      aPlane[i] = rgba[p] / 255;
    }
    const skipFn = skipMode === "catmull_rom" ? catmullRomUpscalePlane : bilinearUpscalePlane;
    const outA = skipFn(aPlane, width, height, modelScale);

    const outLen = outW * outH;
    const outRgba = new Uint8ClampedArray(outLen * 4);
    for (let i = 0, p = 0; i < outLen; i++, p += 4) {
      outRgba[p] = Math.round(clamp01(outR[i]) * 255);
      outRgba[p + 1] = Math.round(clamp01(outG[i]) * 255);
      outRgba[p + 2] = Math.round(clamp01(outB[i]) * 255);
      outRgba[p + 3] = Math.round(clamp01(outA[i]) * 255);
    }
    return outRgba;
  }

  _upscaleTiled(rgba, width, height, options = {}, progressOffset = 0, progressSpan = 1) {
    const modelScale = this.model.manifest.scale || 2;
    const tileSize = options.tileSize ?? 256;
    const defaultOverlap = Math.max(16, (this.model.manifest.receptive_radius || 8) + 2);
    const overlap = options.overlap ?? defaultOverlap;
    const tiles = planTiles(width, height, tileSize, overlap);
    if (tiles.length === 1) {
      const out = this._upscaleTileRgba(rgba, width, height);
      options.onProgress?.(progressOffset + progressSpan);
      return out;
    }

    const out = new Uint8ClampedArray(width * modelScale * height * modelScale * 4);
    for (let i = 0; i < tiles.length; i++) {
      if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
      const t = tiles[i];
      const crop = cropRgba(rgba, width, t.srcX, t.srcY, t.srcW, t.srcH);
      const tileOut = this._upscaleTileRgba(crop, t.srcW, t.srcH);
      copyTileOutput(tileOut, t.srcW, out, width, t.validX, t.validY, t.validW, t.validH, t.dstX, t.dstY, modelScale);
      options.onProgress?.(progressOffset + ((i + 1) / tiles.length) * progressSpan);
    }
    return out;
  }

  upscaleRgba(rgba, width, height, options = {}) {
    const modelScale = this.model.manifest.scale || 2;
    const scale = options.scale ?? modelScale;
    if (scale === modelScale) {
      return this._upscaleTiled(rgba, width, height, options, 0, 1);
    }
    if (modelScale === 2 && scale === 4) {
      const mid = this._upscaleTiled(rgba, width, height, options, 0, 0.25);
      return this._upscaleTiled(mid, width * 2, height * 2, options, 0.25, 0.75);
    }
    throw new Error(`Unsupported scale: ${scale} for ${modelScale}x model.`);
  }

  async upscaleToImageData(source, options = {}) {
    const scale = options.scale ?? (this.model.manifest.scale || 2);
    const imgData = sourceToImageData(source);
    const outRgba = this.upscaleRgba(imgData.data, imgData.width, imgData.height, options);
    return new ImageData(outRgba, imgData.width * scale, imgData.height * scale);
  }

  async upscaleToBlob(source, options = {}) {
    const imgData = await this.upscaleToImageData(source, options);
    const canvas = document.createElement("canvas");
    canvas.width = imgData.width;
    canvas.height = imgData.height;
    canvas.getContext("2d").putImageData(imgData, 0, 0);
    return new Promise((resolve, reject) => {
      canvas.toBlob(
        (blob) => (blob ? resolve(blob) : reject(new Error("Failed to encode image blob."))),
        options.type || "image/png",
        options.quality,
      );
    });
  }

  async renderToCanvas(source, canvas, options = {}) {
    const scale = options.scale ?? (this.model.manifest.scale || 2);
    const split = options.split ?? 0;
    const imgData = sourceToImageData(source);
    const outW = imgData.width * scale;
    const outH = imgData.height * scale;
    const outRgba = this.upscaleRgba(imgData.data, imgData.width, imgData.height, options);

    const srcCanvas = document.createElement("canvas");
    srcCanvas.width = imgData.width;
    srcCanvas.height = imgData.height;
    srcCanvas.getContext("2d").putImageData(imgData, 0, 0);

    const upCanvas = document.createElement("canvas");
    upCanvas.width = outW;
    upCanvas.height = outH;
    upCanvas.getContext("2d").putImageData(new ImageData(outRgba, outW, outH), 0, 0);

    if (canvas.width !== outW || canvas.height !== outH) {
      canvas.width = outW;
      canvas.height = outH;
    }
    this._lastSrc = srcCanvas;
    this._lastUp = upCanvas;
    this.presentOnly(canvas, split);
    return { width: outW, height: outH };
  }

  presentOnly(canvas, split = 0) {
    if (!this._lastSrc || !this._lastUp) return;
    const ctx = canvas.getContext("2d");
    const outW = canvas.width;
    const outH = canvas.height;
    const cut = Math.round(outW * Math.max(0, Math.min(1, split)));
    ctx.drawImage(this._lastUp, 0, 0);
    if (cut > 0) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, cut, outH);
      ctx.clip();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(this._lastSrc, 0, 0, outW, outH);
      ctx.restore();
    }
  }

  destroy() {
    this._lastSrc = null;
    this._lastUp = null;
  }
}
