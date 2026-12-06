// SPDX-FileCopyrightText: 2026 perennialtech contributors
// SPDX-License-Identifier: MIT

/**
 * Clean-still RGB helpers, 2x/4x bilinear and Catmull-Rom interpolation, and IEEE-754 float16 decode.
 */

export function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * Exact 4-tap Catmull-Rom cubic weights (a = -0.5) for fractional offset t in [0, 1).
 */
export function catmullRomWeights(t) {
  const t2 = t * t;
  const t3 = t2 * t;
  return [
    -0.5 * t3 + t2 - 0.5 * t,
    1.5 * t3 - 2.5 * t2 + 1.0,
    -1.5 * t3 + 2.0 * t2 + 0.5 * t,
    0.5 * t3 - 0.5 * t2,
  ];
}

/**
 * Decode an array of IEEE-754 binary16 (uint16) values into Float32Array.
 */
export function float16ToFloat32(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i];
    const sign = h & 0x8000 ? -1 : 1;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x03ff;
    if (exp === 0) {
      out[i] = sign * Math.pow(2, -14) * (frac / 1024);
    } else if (exp === 31) {
      out[i] = frac === 0 ? sign * Infinity : NaN;
    } else {
      out[i] = sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
    }
  }
  return out;
}

/**
 * Convert RGBA Uint8ClampedArray/Uint8Array (width x height) to normalized planar RGB Float32Array [3, H, W].
 */
export function rgbaToPlanarRgb(rgba, width, height) {
  const n = width * height;
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    r[i] = rgba[p] / 255;
    g[i] = rgba[p + 1] / 255;
    b[i] = rgba[p + 2] / 255;
  }
  return { r, g, b };
}

/**
 * Bilinear upscale of a single Float32Array plane matching PyTorch align_corners=False / WebGPU linear sampling.
 */
export function bilinearUpscalePlane(src, width, height, scale = 2) {
  const outW = width * scale;
  const outH = height * scale;
  const invScale = 1 / scale;
  const dst = new Float32Array(outW * outH);
  for (let oy = 0; oy < outH; oy++) {
    const sy = Math.max(0, Math.min(height - 1, (oy + 0.5) * invScale - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(height - 1, y0 + 1);
    const fy = sy - y0;
    const wy0 = 1 - fy;
    const row0 = y0 * width;
    const row1 = y1 * width;
    const outRow = oy * outW;
    for (let ox = 0; ox < outW; ox++) {
      const sx = Math.max(0, Math.min(width - 1, (ox + 0.5) * invScale - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(width - 1, x0 + 1);
      const fx = sx - x0;
      const wx0 = 1 - fx;
      const v00 = src[row0 + x0];
      const v10 = src[row0 + x1];
      const v01 = src[row1 + x0];
      const v11 = src[row1 + x1];
      dst[outRow + ox] = (v00 * wx0 + v10 * fx) * wy0 + (v01 * wx0 + v11 * fx) * fy;
    }
  }
  return dst;
}

/**
 * 2x bilinear upscale of a single Float32Array plane matching PyTorch align_corners=False / WebGPU linear sampling.
 */
export function bilinear2xPlane(src, width, height) {
  return bilinearUpscalePlane(src, width, height, 2);
}

/**
 * Separable 4-tap Catmull-Rom (a=-0.5, align_corners=False, clamp-to-edge) upscale of a single Float32Array plane.
 */
export function catmullRomUpscalePlane(src, width, height, scale = 2) {
  const outW = width * scale;
  const outH = height * scale;
  const invScale = 1 / scale;
  const maxX = width - 1;
  const maxY = height - 1;

  const xIdx0 = new Int32Array(outW);
  const xIdx1 = new Int32Array(outW);
  const xIdx2 = new Int32Array(outW);
  const xIdx3 = new Int32Array(outW);
  const wx0 = new Float32Array(outW);
  const wx1 = new Float32Array(outW);
  const wx2 = new Float32Array(outW);
  const wx3 = new Float32Array(outW);

  for (let ox = 0; ox < outW; ox++) {
    const u = (ox + 0.5) * invScale - 0.5;
    const ix = Math.floor(u);
    const [w0, w1, w2, w3] = catmullRomWeights(u - ix);
    xIdx0[ox] = Math.max(0, Math.min(maxX, ix - 1));
    xIdx1[ox] = Math.max(0, Math.min(maxX, ix));
    xIdx2[ox] = Math.max(0, Math.min(maxX, ix + 1));
    xIdx3[ox] = Math.max(0, Math.min(maxX, ix + 2));
    wx0[ox] = w0;
    wx1[ox] = w1;
    wx2[ox] = w2;
    wx3[ox] = w3;
  }

  const tmp = new Float32Array(outW * height);
  for (let y = 0; y < height; y++) {
    const srcRow = y * width;
    const tmpRow = y * outW;
    for (let ox = 0; ox < outW; ox++) {
      tmp[tmpRow + ox] =
        src[srcRow + xIdx0[ox]] * wx0[ox] +
        src[srcRow + xIdx1[ox]] * wx1[ox] +
        src[srcRow + xIdx2[ox]] * wx2[ox] +
        src[srcRow + xIdx3[ox]] * wx3[ox];
    }
  }

  const dst = new Float32Array(outW * outH);
  for (let oy = 0; oy < outH; oy++) {
    const v = (oy + 0.5) * invScale - 0.5;
    const iy = Math.floor(v);
    const [wy0, wy1, wy2, wy3] = catmullRomWeights(v - iy);
    const r0 = Math.max(0, Math.min(maxY, iy - 1)) * outW;
    const r1 = Math.max(0, Math.min(maxY, iy)) * outW;
    const r2 = Math.max(0, Math.min(maxY, iy + 1)) * outW;
    const r3 = Math.max(0, Math.min(maxY, iy + 2)) * outW;
    const outRow = oy * outW;
    for (let ox = 0; ox < outW; ox++) {
      dst[outRow + ox] =
        tmp[r0 + ox] * wy0 +
        tmp[r1 + ox] * wy1 +
        tmp[r2 + ox] * wy2 +
        tmp[r3 + ox] * wy3;
    }
  }
  return dst;
}

/**
 * Bilinear upscale of packed RGBA bytes (width x height -> (scale*W) x (scale*H)).
 */
export function bilinearUpscaleRgba(rgba, width, height, scale = 2) {
  const outW = width * scale;
  const outH = height * scale;
  const invScale = 1 / scale;
  const dst = new Uint8ClampedArray(outW * outH * 4);
  for (let oy = 0; oy < outH; oy++) {
    const sy = Math.max(0, Math.min(height - 1, (oy + 0.5) * invScale - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(height - 1, y0 + 1);
    const fy = sy - y0;
    const wy0 = 1 - fy;
    const row0 = y0 * width * 4;
    const row1 = y1 * width * 4;
    const outRow = oy * outW * 4;
    for (let ox = 0; ox < outW; ox++) {
      const sx = Math.max(0, Math.min(width - 1, (ox + 0.5) * invScale - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(width - 1, x0 + 1);
      const fx = sx - x0;
      const wx0 = 1 - fx;
      const p00 = row0 + x0 * 4;
      const p10 = row0 + x1 * 4;
      const p01 = row1 + x0 * 4;
      const p11 = row1 + x1 * 4;
      const dp = outRow + ox * 4;
      for (let c = 0; c < 4; c++) {
        const v = (rgba[p00 + c] * wx0 + rgba[p10 + c] * fx) * wy0 + (rgba[p01 + c] * wx0 + rgba[p11 + c] * fx) * fy;
        dst[dp + c] = Math.round(v);
      }
    }
  }
  return dst;
}

/**
 * 2x bilinear upscale of packed RGBA bytes (width x height -> 2W x 2H).
 */
export function bilinear2xRgba(rgba, width, height) {
  return bilinearUpscaleRgba(rgba, width, height, 2);
}

/**
 * Catmull-Rom upscale of packed RGBA bytes (width x height -> (scale*W) x (scale*H)).
 */
export function catmullRomUpscaleRgba(rgba, width, height, scale = 2) {
  const n = width * height;
  const planes = [new Float32Array(n), new Float32Array(n), new Float32Array(n), new Float32Array(n)];
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    planes[0][i] = rgba[p];
    planes[1][i] = rgba[p + 1];
    planes[2][i] = rgba[p + 2];
    planes[3][i] = rgba[p + 3];
  }
  const up = planes.map((pl) => catmullRomUpscalePlane(pl, width, height, scale));
  const outLen = width * scale * height * scale;
  const dst = new Uint8ClampedArray(outLen * 4);
  for (let i = 0, p = 0; i < outLen; i++, p += 4) {
    dst[p] = Math.round(up[0][i]);
    dst[p + 1] = Math.round(up[1][i]);
    dst[p + 2] = Math.round(up[2][i]);
    dst[p + 3] = Math.round(up[3][i]);
  }
  return dst;
}
