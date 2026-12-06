// SPDX-FileCopyrightText: 2026 perennialtech contributors
// SPDX-License-Identifier: MIT

/**
 * WGSL compute and render shader builders for clean-still RGB ArtCNN models (C-series & R-series).
 *
 * All intermediate feature maps use planar vec4<F> storage buffers indexed as:
 *   ((z * height + y) * width + x)
 * When `useF16` is true (adapters with `shader-f16`), weights, workgroup tiles,
 * and intermediate feature buffers use `f16` / `vec4<f16>` / `mat4x4<f16>`.
 */

export const WG_X = 8;
export const WG_Y = 8;
const TILE_W = WG_X + 2;
const TILE_H = WG_Y + 2;
const TILE_AREA = TILE_W * TILE_H;

function types(useF16) {
  return useF16
    ? {
        enable: "enable f16;\n",
        F: "f16",
        V3: "vec3<f16>",
        V4: "vec4<f16>",
        M4: "mat4x4<f16>",
        zeroV4: "vec4<f16>(0.0h)",
        lit: (v) => `${Number(v).toFixed(6)}h`,
      }
    : {
        enable: "",
        F: "f32",
        V3: "vec3<f32>",
        V4: "vec4<f32>",
        M4: "mat4x4<f32>",
        zeroV4: "vec4<f32>(0.0)",
        lit: (v) => `${Number(v).toFixed(6)}`,
      };
}

function preluConstDecl(preluSlopes, countV4, t) {
  if (!preluSlopes || preluSlopes.length !== countV4 * 4) return "";
  const vecs = [];
  for (let p = 0; p < countV4; p++) {
    const a = t.lit(preluSlopes[p * 4]);
    const b = t.lit(preluSlopes[p * 4 + 1]);
    const c = t.lit(preluSlopes[p * 4 + 2]);
    const d = t.lit(preluSlopes[p * 4 + 3]);
    vecs.push(`${t.V4}(${a}, ${b}, ${c}, ${d})`);
  }
  return `const PRELU_SLOPES = array<${t.V4}, ${countV4}>(${vecs.join(", ")});\n`;
}

function activationExpr(varName, activation, leakySlope, t, preluSlopes = null) {
  if (activation === "relu") {
    return `max(${varName}, ${t.zeroV4})`;
  }
  if (activation === "leaky_relu") {
    return `max(${varName}, ${varName} * ${t.lit(leakySlope)})`;
  }
  if (activation === "prelu" && preluSlopes) {
    return `max(${varName}, ${varName} * PRELU_SLOPES[p])`;
  }
  return varName;
}

/**
 * First 3x3 convolution: 3-channel RGB texture_2d<f32> -> C_OUT_V4 planar vec4<F> buffer.
 */
export function buildConvIn3Shader({ cOutV4, activation = "none", leakySlope = 0.1, preluSlopes = null, useF16 = false }) {
  const t = types(useF16);
  const preluDecl = activation === "prelu" ? preluConstDecl(preluSlopes, cOutV4, t) : "";
  const act = activationExpr("acc", activation, leakySlope, t, preluSlopes);
  const rgbExpr = useF16
    ? "vec4<f16>(vec3<f16>(textureLoad(srcTex, vec2<i32>(sx, sy), 0).rgb), 0.0h)"
    : "vec4<f32>(textureLoad(srcTex, vec2<i32>(sx, sy), 0).rgb, 0.0)";
  return /* wgsl */ `${t.enable}
struct Dims {
  width: u32,
  height: u32,
};

const C_OUT_V4: u32 = ${cOutV4}u;
const TILE_W: u32 = ${TILE_W}u;
const TILE_H: u32 = ${TILE_H}u;
const TILE_AREA: u32 = ${TILE_AREA}u;

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> params: array<${t.V4}>;
@group(0) @binding(3) var<storage, read_write> outBuf: array<${t.V4}>;

${preluDecl}var<workgroup> tile: array<${t.V4}, ${TILE_AREA}>;

@compute @workgroup_size(${WG_X}, ${WG_Y})
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let baseX = i32(wid.x * ${WG_X}u) - 1;
  let baseY = i32(wid.y * ${WG_Y}u) - 1;
  let w = i32(dims.width);
  let h = i32(dims.height);

  for (var ty = lid.y; ty < TILE_H; ty += ${WG_Y}u) {
    let sy = baseY + i32(ty);
    for (var tx = lid.x; tx < TILE_W; tx += ${WG_X}u) {
      let sx = baseX + i32(tx);
      var v = ${t.zeroV4};
      if (sx >= 0 && sx < w && sy >= 0 && sy < h) {
        v = ${rgbExpr};
      }
      tile[ty * TILE_W + tx] = v;
    }
  }
  workgroupBarrier();

  if (gid.x >= dims.width || gid.y >= dims.height) {
    return;
  }

  let planeStride = dims.width * dims.height;
  let outPix = gid.y * dims.width + gid.x;

  for (var p = 0u; p < C_OUT_V4; p++) {
    var acc = params[p];
    let wBase = C_OUT_V4 + p * 27u;
    for (var ky = 0u; ky < 3u; ky++) {
      let rowBase = (lid.y + ky) * TILE_W + lid.x;
      for (var kx = 0u; kx < 3u; kx++) {
        let v = tile[rowBase + kx];
        let wOff = wBase + (ky * 3u + kx) * 3u;
        acc += params[wOff] * v.x + params[wOff + 1u] * v.y + params[wOff + 2u] * v.z;
      }
    }
    outBuf[p * planeStride + outPix] = ${act};
  }
}
`;
}

/**
 * Dense 3x3 convolution: C_IN_V4 planar vec4<F> -> C_OUT_V4 planar vec4<F>.
 * When `residualAdd` is true, adds `resBuf[p * planeStride + outPix]` before activation.
 */
export function buildConvDenseShader({
  cInV4,
  cOutV4,
  activation = "none",
  leakySlope = 0.1,
  preluSlopes = null,
  residualAdd = false,
  useF16 = false,
}) {
  const t = types(useF16);
  const preluDecl = activation === "prelu" ? preluConstDecl(preluSlopes, cOutV4, t) : "";
  const act = activationExpr("acc", activation, leakySlope, t, preluSlopes);
  const sharedElems = TILE_AREA * cInV4;
  const resBinding = residualAdd
    ? `@group(0) @binding(4) var<storage, read> resBuf: array<${t.V4}>;\n`
    : "";
  const resAddStmt = residualAdd ? `    acc += resBuf[p * planeStride + outPix];\n` : "";

  return /* wgsl */ `${t.enable}
struct Dims {
  width: u32,
  height: u32,
};

const C_IN_V4: u32 = ${cInV4}u;
const C_OUT_V4: u32 = ${cOutV4}u;
const TILE_W: u32 = ${TILE_W}u;
const TILE_H: u32 = ${TILE_H}u;
const TILE_AREA: u32 = ${TILE_AREA}u;

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> inp: array<${t.V4}>;
@group(0) @binding(2) var<storage, read> params: array<${t.V4}>;
@group(0) @binding(3) var<storage, read_write> outBuf: array<${t.V4}>;
${resBinding}
${preluDecl}var<workgroup> tile: array<${t.V4}, ${sharedElems}>;

@compute @workgroup_size(${WG_X}, ${WG_Y})
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let baseX = i32(wid.x * ${WG_X}u) - 1;
  let baseY = i32(wid.y * ${WG_Y}u) - 1;
  let w = i32(dims.width);
  let h = i32(dims.height);
  let planeStride = dims.width * dims.height;

  for (var ty = lid.y; ty < TILE_H; ty += ${WG_Y}u) {
    let sy = baseY + i32(ty);
    for (var tx = lid.x; tx < TILE_W; tx += ${WG_X}u) {
      let sx = baseX + i32(tx);
      let inBounds = (sx >= 0 && sx < w && sy >= 0 && sy < h);
      let pix = select(0u, u32(sy) * dims.width + u32(sx), inBounds);
      let tOff = ty * TILE_W + tx;
      for (var z = 0u; z < C_IN_V4; z++) {
        tile[z * TILE_AREA + tOff] = select(${t.zeroV4}, inp[z * planeStride + pix], inBounds);
      }
    }
  }
  workgroupBarrier();

  if (gid.x >= dims.width || gid.y >= dims.height) {
    return;
  }

  let outPix = gid.y * dims.width + gid.x;

  for (var p = 0u; p < C_OUT_V4; p++) {
    var acc = params[p];
    let pBase = C_OUT_V4 + p * C_IN_V4 * 36u;
    for (var z = 0u; z < C_IN_V4; z++) {
      let zTile = z * TILE_AREA;
      let zBase = pBase + z * 36u;
      for (var ky = 0u; ky < 3u; ky++) {
        let rowBase = zTile + (lid.y + ky) * TILE_W + lid.x;
        for (var kx = 0u; kx < 3u; kx++) {
          let v = tile[rowBase + kx];
          let mOff = zBase + (ky * 3u + kx) * 4u;
          let m = ${t.M4}(params[mOff], params[mOff + 1u], params[mOff + 2u], params[mOff + 3u]);
          acc += m * v;
        }
      }
    }
${resAddStmt}    outBuf[p * planeStride + outPix] = ${act};
  }
}
`;
}

/**
 * Fused final pass for RGB 2x or 4x PixelShuffle:
 *   1. Loads (mix_global + conv0_skip) into shared memory
 *   2. Runs F -> 12 (2x: 3 vec4s) or F -> 48 (4x: 12 vec4s) 3x3 conv
 *   3. Adds optional bilinear or Catmull-Rom RGB skip from srcTex, preserves alpha,
 *      and writes scale x scale RGBA pixels.
 */
export function buildFinalD2SRgbOutShader({
  cInV4,
  scale = 2,
  inputSkip = true,
  skipMode = "bilinear",
  useF16 = false,
}) {
  if (scale !== 2 && scale !== 4) {
    throw new Error(`Unsupported scale: ${scale}. Expected 2 or 4.`);
  }
  if (skipMode !== "bilinear" && skipMode !== "catmull_rom") {
    throw new Error(`Unsupported skipMode: ${skipMode}. Expected "bilinear" or "catmull_rom".`);
  }
  const t = types(useF16);
  const sharedElems = TILE_AREA * cInV4;
  const skipExpr = inputSkip ? " + baseRgba.rgb" : "";
  const cast3 = useF16
    ? "vec3<f32>(f32(rVal), f32(gVal), f32(bVal))"
    : "vec3<f32>(rVal, gVal, bVal)";
  const invScaleLit = scale === 4 ? "0.25" : "0.5";

  const samplerBinding =
    skipMode === "bilinear" ? "@group(0) @binding(5) var linSampler: sampler;\n" : "";

  const skipHelpers =
    skipMode === "catmull_rom"
      ? `fn catmullRomWeights(t: f32) -> vec4<f32> {
  let t2 = t * t;
  let t3 = t2 * t;
  return vec4<f32>(
    -0.5 * t3 + t2 - 0.5 * t,
    1.5 * t3 - 2.5 * t2 + 1.0,
    -1.5 * t3 + 2.0 * t2 + 0.5 * t,
    0.5 * t3 - 0.5 * t2,
  );
}

fn sampleCatmullRomRow(y: i32, x0: i32, x1: i32, x2: i32, x3: i32, wx: vec4<f32>) -> vec4<f32> {
  return
    textureLoad(srcTex, vec2<i32>(x0, y), 0) * wx.x +
    textureLoad(srcTex, vec2<i32>(x1, y), 0) * wx.y +
    textureLoad(srcTex, vec2<i32>(x2, y), 0) * wx.z +
    textureLoad(srcTex, vec2<i32>(x3, y), 0) * wx.w;
}

fn sampleCatmullRom(ox: u32, oy: u32) -> vec4<f32> {
  let u = (f32(ox) + 0.5) * ${invScaleLit} - 0.5;
  let v = (f32(oy) + 0.5) * ${invScaleLit} - 0.5;
  let ix = i32(floor(u));
  let iy = i32(floor(v));
  let wx = catmullRomWeights(u - f32(ix));
  let wy = catmullRomWeights(v - f32(iy));
  let maxX = i32(dims.width) - 1;
  let maxY = i32(dims.height) - 1;
  let x0 = clamp(ix - 1, 0, maxX);
  let x1 = clamp(ix, 0, maxX);
  let x2 = clamp(ix + 1, 0, maxX);
  let x3 = clamp(ix + 2, 0, maxX);
  let y0 = clamp(iy - 1, 0, maxY);
  let y1 = clamp(iy, 0, maxY);
  let y2 = clamp(iy + 1, 0, maxY);
  let y3 = clamp(iy + 2, 0, maxY);
  return
    sampleCatmullRomRow(y0, x0, x1, x2, x3, wx) * wy.x +
    sampleCatmullRomRow(y1, x0, x1, x2, x3, wx) * wy.y +
    sampleCatmullRomRow(y2, x0, x1, x2, x3, wx) * wy.z +
    sampleCatmullRomRow(y3, x0, x1, x2, x3, wx) * wy.w;
}

fn writeSubpixel(ox: u32, oy: u32, rVal: ${t.F}, gVal: ${t.F}, bVal: ${t.F}, invOutSize: vec2<f32>) {
  let _unused = invOutSize;
  let baseRgba = sampleCatmullRom(ox, oy);
  let resRgb = ${cast3};
  let rgbOut = clamp(resRgb${skipExpr}, vec3<f32>(0.0), vec3<f32>(1.0));
  let aOut = clamp(baseRgba.a, 0.0, 1.0);
  textureStore(outTex, vec2<i32>(i32(ox), i32(oy)), vec4<f32>(rgbOut, aOut));
}`
      : `fn writeSubpixel(ox: u32, oy: u32, rVal: ${t.F}, gVal: ${t.F}, bVal: ${t.F}, invOutSize: vec2<f32>) {
  let uv = (vec2<f32>(f32(ox), f32(oy)) + vec2<f32>(0.5, 0.5)) * invOutSize;
  let baseRgba = textureSampleLevel(srcTex, linSampler, uv, 0.0);
  let resRgb = ${cast3};
  let rgbOut = clamp(resRgb${skipExpr}, vec3<f32>(0.0), vec3<f32>(1.0));
  textureStore(outTex, vec2<i32>(i32(ox), i32(oy)), vec4<f32>(rgbOut, baseRgba.a));
}`;

  const convAndWriteBody =
    scale === 2
      ? `  var acc0 = params[0];
  var acc1 = params[1];
  var acc2 = params[2];
  let strideP = C_IN_V4 * 36u;
  let b0 = 3u;
  let b1 = 3u + strideP;
  let b2 = 3u + strideP * 2u;

  for (var z = 0u; z < C_IN_V4; z++) {
    let zTile = z * TILE_AREA;
    let zOff = z * 36u;
    for (var ky = 0u; ky < 3u; ky++) {
      let rowBase = zTile + (lid.y + ky) * TILE_W + lid.x;
      for (var kx = 0u; kx < 3u; kx++) {
        let v = tile[rowBase + kx];
        let kOff = zOff + (ky * 3u + kx) * 4u;
        let m0 = ${t.M4}(params[b0 + kOff], params[b0 + kOff + 1u], params[b0 + kOff + 2u], params[b0 + kOff + 3u]);
        let m1 = ${t.M4}(params[b1 + kOff], params[b1 + kOff + 1u], params[b1 + kOff + 2u], params[b1 + kOff + 3u]);
        let m2 = ${t.M4}(params[b2 + kOff], params[b2 + kOff + 1u], params[b2 + kOff + 2u], params[b2 + kOff + 3u]);
        acc0 += m0 * v;
        acc1 += m1 * v;
        acc2 += m2 * v;
      }
    }
  }

  let ox = gid.x * 2u;
  let oy = gid.y * 2u;
  let invOutSize = vec2<f32>(1.0 / f32(dims.width * 2u), 1.0 / f32(dims.height * 2u));
  writeSubpixel(ox, oy, acc0.x, acc1.x, acc2.x, invOutSize);
  writeSubpixel(ox + 1u, oy, acc0.y, acc1.y, acc2.y, invOutSize);
  writeSubpixel(ox, oy + 1u, acc0.z, acc1.z, acc2.z, invOutSize);
  writeSubpixel(ox + 1u, oy + 1u, acc0.w, acc1.w, acc2.w, invOutSize);`
      : `  var acc = array<${t.V4}, 12>(
    params[0], params[1], params[2], params[3],
    params[4], params[5], params[6], params[7],
    params[8], params[9], params[10], params[11],
  );
  let strideP = C_IN_V4 * 36u;

  for (var z = 0u; z < C_IN_V4; z++) {
    let zTile = z * TILE_AREA;
    let zOff = z * 36u;
    for (var ky = 0u; ky < 3u; ky++) {
      let rowBase = zTile + (lid.y + ky) * TILE_W + lid.x;
      for (var kx = 0u; kx < 3u; kx++) {
        let v = tile[rowBase + kx];
        let kOff = zOff + (ky * 3u + kx) * 4u;
        for (var p = 0u; p < 12u; p++) {
          let pOff = 12u + p * strideP + kOff;
          let m = ${t.M4}(params[pOff], params[pOff + 1u], params[pOff + 2u], params[pOff + 3u]);
          acc[p] += m * v;
        }
      }
    }
  }

  let ox = gid.x * 4u;
  let oy = gid.y * 4u;
  let invOutSize = vec2<f32>(1.0 / f32(dims.width * 4u), 1.0 / f32(dims.height * 4u));
  for (var dy = 0u; dy < 4u; dy++) {
    let rRow = acc[dy];
    let gRow = acc[4u + dy];
    let bRow = acc[8u + dy];
    writeSubpixel(ox, oy + dy, rRow.x, gRow.x, bRow.x, invOutSize);
    writeSubpixel(ox + 1u, oy + dy, rRow.y, gRow.y, bRow.y, invOutSize);
    writeSubpixel(ox + 2u, oy + dy, rRow.z, gRow.z, bRow.z, invOutSize);
    writeSubpixel(ox + 3u, oy + dy, rRow.w, gRow.w, bRow.w, invOutSize);
  }`;

  return /* wgsl */ `${t.enable}
struct Dims {
  width: u32,
  height: u32,
};

const C_IN_V4: u32 = ${cInV4}u;
const TILE_W: u32 = ${TILE_W}u;
const TILE_H: u32 = ${TILE_H}u;
const TILE_AREA: u32 = ${TILE_AREA}u;

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> mixBuf: array<${t.V4}>;
@group(0) @binding(2) var<storage, read> skipBuf: array<${t.V4}>;
@group(0) @binding(3) var<storage, read> params: array<${t.V4}>;
@group(0) @binding(4) var srcTex: texture_2d<f32>;
${samplerBinding}@group(0) @binding(6) var outTex: texture_storage_2d<rgba8unorm, write>;

var<workgroup> tile: array<${t.V4}, ${sharedElems}>;

${skipHelpers}

@compute @workgroup_size(${WG_X}, ${WG_Y})
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let baseX = i32(wid.x * ${WG_X}u) - 1;
  let baseY = i32(wid.y * ${WG_Y}u) - 1;
  let w = i32(dims.width);
  let h = i32(dims.height);
  let planeStride = dims.width * dims.height;

  for (var ty = lid.y; ty < TILE_H; ty += ${WG_Y}u) {
    let sy = baseY + i32(ty);
    for (var tx = lid.x; tx < TILE_W; tx += ${WG_X}u) {
      let sx = baseX + i32(tx);
      let inBounds = (sx >= 0 && sx < w && sy >= 0 && sy < h);
      let pix = select(0u, u32(sy) * dims.width + u32(sx), inBounds);
      let tOff = ty * TILE_W + tx;
      for (var z = 0u; z < C_IN_V4; z++) {
        let idx = z * planeStride + pix;
        tile[z * TILE_AREA + tOff] = select(${t.zeroV4}, mixBuf[idx] + skipBuf[idx], inBounds);
      }
    }
  }
  workgroupBarrier();

  if (gid.x >= dims.width || gid.y >= dims.height) {
    return;
  }

${convAndWriteBody}
}
`;
}

/**
 * Fullscreen render shader that displays either ArtCNN output or a live split
 * comparison against bilinear upscale of the source texture.
 */
export function buildPresentShader() {
  return /* wgsl */ `
struct PresentParams {
  split: f32,
  showLine: f32,
  _pad0: f32,
  _pad1: f32,
};

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vsMain(@builtin(vertex_index) idx: u32) -> VSOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -3.0),
    vec2<f32>(3.0, 1.0),
    vec2<f32>(-1.0, 1.0),
  );
  let p = positions[idx];
  var out: VSOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

@group(0) @binding(0) var<uniform> params: PresentParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var upTex: texture_2d<f32>;
@group(0) @binding(3) var linSampler: sampler;

@fragment
fn fsMain(in: VSOut) -> @location(0) vec4<f32> {
  let srcCol = textureSample(srcTex, linSampler, in.uv);
  let upCol = textureSample(upTex, linSampler, in.uv);
  return select(upCol, srcCol, in.uv.x < params.split);
}
`;
}
