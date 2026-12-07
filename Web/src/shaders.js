// SPDX-FileCopyrightText: 2026 perennialtech contributors
// SPDX-License-Identifier: MIT

/**
 * WGSL compute and render shader builders for clean-still RGB ArtCNN models (C-series & R-series).
 *
 * All intermediate feature maps use planar vec4<F> storage buffers indexed as:
 *   ((z * tileH + y) * tileW + x)
 * Source and output RGBA images use tightly packed linear u32 (rgba8unorm) storage buffers
 * decoded/encoded with unpack4x8unorm / pack4x8unorm.
 *
 * Wide dense 3x3 convolutions (cInV4 >= 4, cOutV4 >= 4, cOutV4 % 4 === 0) use fused
 * single-pass in-workgroup Winograd F(2x2, 3x3) (2.25x fewer MACs, 4x4 register-blocked
 * frequency GEMM, <= 12 KB LDS, zero intermediate transform buffers).
 * Lightweight layers (conv_in3, C3F8 dense, features_d2s) use coalesced 8x8 direct kernels.
 */

export const WG_X = 8;
export const WG_Y = 8;
const TILE_W = WG_X + 2;
const TILE_H = WG_Y + 2;
const TILE_AREA = TILE_W * TILE_H;

const TILE_PARAMS_STRUCT = /* wgsl */ `
struct TileParams {
  tileW: u32,
  tileH: u32,
  actX: u32,
  actY: u32,
  actW: u32,
  actH: u32,
  srcX: u32,
  srcY: u32,
  fullW: u32,
  dstX: u32,
  dstY: u32,
  outW: u32,
};
`;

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

function activationExpr(varName, activation, leakySlope, t, slopeExpr = null) {
  if (activation === "relu") {
    return `max(${varName}, ${t.zeroV4})`;
  }
  if (activation === "leaky_relu") {
    return `max(${varName}, ${varName} * ${t.lit(leakySlope)})`;
  }
  if (activation === "prelu" && slopeExpr) {
    return `max(${varName}, ${varName} * ${slopeExpr})`;
  }
  return varName;
}

function catmullRomWeightsExact(t) {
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
 * Returns true if a dense 3x3 layer qualifies for fused single-pass Winograd F(2x2, 3x3).
 * Supported whenever cInV4 >= 4, cOutV4 >= 4, cOutV4 % 4 === 0, and (cOutV4 / 4) * 64 <= 256.
 */
export function useWinogradF23({ cInV4, cOutV4 }) {
  return cInV4 >= 4 && cOutV4 >= 4 && cOutV4 % 4 === 0 && cOutV4 <= 16;
}

export function denseDispatchConfig({ cInV4, cOutV4 }) {
  if (useWinogradF23({ cInV4, cOutV4 })) {
    return { outTileX: 8, outTileY: 8, gz: 1, winograd: true };
  }
  return { outTileX: WG_X, outTileY: WG_Y, gz: 1, winograd: false };
}

export function in3DispatchConfig() {
  return { outTileX: WG_X, outTileY: WG_Y, gz: 1 };
}

export function d2sDispatchConfig() {
  return { outTileX: WG_X, outTileY: WG_Y, gz: 1 };
}

/**
 * Fused single-pass in-workgroup Winograd F(2x2, 3x3) convolution shader.
 *
 * Output per workgroup: 8x8 pixels = 16 Winograd 2x2 tiles (input patch 10x10 = 100 pixels).
 * Workgroup size: 64 * (C_OUT_V4 / 4) threads (128 for F=32, 192 for F=48, 256 for F=64).
 *   - Phase 1: Z-chunked cooperative load of 10x10 input + B^T d B into shared memory ldsV.
 *   - Phase 2: Register-blocked 4-tile x 4-output-vec4 GEMM per frequency (256 FMAs per 4 LDS + 4 weight loads).
 *   - Phase 3: Staged write of M to ldsV, cooperative A^T M A output transform + bias + residual + activation.
 *
 * Weight buffer layout (`params`, array<vec4<F>>):
 *   [0 .. C_OUT_V4): biases
 *   [C_OUT_V4 .. C_OUT_V4 + 16 * C_IN_V4 * C_OUT_V4 * 4): U[freq][z][p][col0..3]
 *   [PRELU_OFF .. PRELU_OFF + C_OUT_V4): optional PReLU slopes
 */
export function buildConvWinogradF23Shader({
  cInV4,
  cOutV4,
  activation = "none",
  leakySlope = 0.1,
  preluSlopes = null,
  residualAdd = false,
  useF16 = false,
}) {
  const t = types(useF16);
  const pGroups = cOutV4 / 4; // 1..4 (2 for F=32, 3 for F=48)
  const wgThreads = 64 * pGroups; // 64, 128, 192, 256
  const zBlk = Math.min(cInV4, useF16 ? 4 : 2);
  const pStage = useF16 ? 4 : 2; // output vec4s transformed per Phase 3 stage (reuses ldsV)
  const ldsInElems = zBlk * 100;
  // ldsV holds max(16 freqs * zBlk * 16 tiles, pStage * 16 tiles * 17 padded freqs)
  const ldsVElems = Math.max(16 * zBlk * 16, pStage * 16 * 17);
  const hasPrelu = activation === "prelu" && Boolean(preluSlopes);
  const preluOff = cOutV4 + 16 * cInV4 * cOutV4 * 4;
  const resBinding = residualAdd
    ? `@group(0) @binding(4) var<storage, read> resBuf: array<${t.V4}>;\n`
    : "";

  const act00 = activationExpr("y00", activation, leakySlope, t, hasPrelu ? "slope" : null);
  const act01 = activationExpr("y01", activation, leakySlope, t, hasPrelu ? "slope" : null);
  const act10 = activationExpr("y10", activation, leakySlope, t, hasPrelu ? "slope" : null);
  const act11 = activationExpr("y11", activation, leakySlope, t, hasPrelu ? "slope" : null);
  const slopeLoad = hasPrelu ? `      let slope = params[${preluOff}u + pIdx];\n` : "";
  const res00 = residualAdd ? `      y00 += resBuf[pPlane + pix00];\n` : "";
  const res01 = residualAdd ? `        y01 += resBuf[pPlane + pix00 + 1u];\n` : "";
  const res10 = residualAdd ? `        y10 += resBuf[pPlane + pix10];\n` : "";
  const res11 = residualAdd ? `          y11 += resBuf[pPlane + pix10 + 1u];\n` : "";

  // Accumulator declarations: m{pi}_{ti} for pi in 0..3, ti in 0..3
  const accDecls = [];
  for (let pi = 0; pi < 4; pi++) {
    accDecls.push(
      `  var m${pi}_0 = ${t.zeroV4}; var m${pi}_1 = ${t.zeroV4}; var m${pi}_2 = ${t.zeroV4}; var m${pi}_3 = ${t.zeroV4};`,
    );
  }

  // GEMM body inside zi loop: load 4 interleaved tiles (bank-conflict-free) x 4 contiguous mat4x4 weights
  const gemmLines = [];
  gemmLines.push(`      let vBase = (freq * Z_BLK + zi) * 16u;`);
  gemmLines.push(`      let v0 = ldsV[vBase + tGroup];`);
  gemmLines.push(`      let v1 = ldsV[vBase + tGroup + 4u];`);
  gemmLines.push(`      let v2 = ldsV[vBase + tGroup + 8u];`);
  gemmLines.push(`      let v3 = ldsV[vBase + tGroup + 12u];`);
  gemmLines.push(`      let wBase = ${cOutV4}u + ((freq * C_IN_V4 + (z0 + zi)) * C_OUT_V4 + pBase) * 4u;`);
  for (let pi = 0; pi < 4; pi++) {
    const off = pi * 4;
    gemmLines.push(`      {
        let w = ${t.M4}(params[wBase + ${off}u], params[wBase + ${off + 1}u], params[wBase + ${off + 2}u], params[wBase + ${off + 3}u]);
        m${pi}_0 += w * v0;
        m${pi}_1 += w * v1;
        m${pi}_2 += w * v2;
        m${pi}_3 += w * v3;
      }`);
  }

  // Phase 3 staged output transform (reusing ldsV with stride 17 on freq for zero bank conflicts)
  const phase3Stages = [];
  for (let pg = 0; pg < pGroups; pg++) {
    const subStages = 4 / pStage; // 1 for f16 (pStage=4), 2 for f32 (pStage=2)
    for (let ss = 0; ss < subStages; ss++) {
      const piStart = ss * pStage;
      const storeM = [];
      for (let k = 0; k < pStage; k++) {
        const pi = piStart + k;
        storeM.push(`      ldsV[(${k}u * 16u + tGroup) * 17u + freq] = m${pi}_0;`);
        storeM.push(`      ldsV[(${k}u * 16u + tGroup + 4u) * 17u + freq] = m${pi}_1;`);
        storeM.push(`      ldsV[(${k}u * 16u + tGroup + 8u) * 17u + freq] = m${pi}_2;`);
        storeM.push(`      ldsV[(${k}u * 16u + tGroup + 12u) * 17u + freq] = m${pi}_3;`);
      }
      const activeThreads = pStage * 16; // 64 for f16, 32 for f32
      phase3Stages.push(`  {
    if (pGroup == ${pg}u) {
${storeM.join("\n")}
    }
    workgroupBarrier();

    if (tid < ${activeThreads}u) {
      let tileIdx = tid & 15u;
      let pLocal = tid >> 4u;
      let pIdx = ${pg * 4 + piStart}u + pLocal;
      let tx = tileIdx & 3u;
      let ty = tileIdx >> 2u;
      let gx0 = wid.x * 8u + tx * 2u;
      let gy0 = wid.y * 8u + ty * 2u;
      if (gx0 < u.actW && gy0 < u.actH) {
        let mBase = (pLocal * 16u + tileIdx) * 17u;
        let q00 = ldsV[mBase + 0u];  let q01 = ldsV[mBase + 1u];  let q02 = ldsV[mBase + 2u];  let q03 = ldsV[mBase + 3u];
        let q10 = ldsV[mBase + 4u];  let q11 = ldsV[mBase + 5u];  let q12 = ldsV[mBase + 6u];  let q13 = ldsV[mBase + 7u];
        let q20 = ldsV[mBase + 8u];  let q21 = ldsV[mBase + 9u];  let q22 = ldsV[mBase + 10u]; let q23 = ldsV[mBase + 11u];
        let q30 = ldsV[mBase + 12u]; let q31 = ldsV[mBase + 13u]; let q32 = ldsV[mBase + 14u]; let q33 = ldsV[mBase + 15u];

        // A^T * M (rows)
        let s00 = q00 + q10 + q20; let s01 = q01 + q11 + q21; let s02 = q02 + q12 + q22; let s03 = q03 + q13 + q23;
        let s10 = q10 - q20 - q30; let s11 = q11 - q21 - q31; let s12 = q12 - q22 - q32; let s13 = q13 - q23 - q33;

        // (A^T * M) * A (cols) + bias
        let bias = params[pIdx];
        var y00 = (s00 + s01 + s02) + bias;
        var y01 = (s01 - s02 - s03) + bias;
        var y10 = (s10 + s11 + s12) + bias;
        var y11 = (s11 - s12 - s13) + bias;

        let ox0 = u.actX + gx0;
        let oy0 = u.actY + gy0;
        let hasX1 = (gx0 + 1u) < u.actW;
        let hasY1 = (gy0 + 1u) < u.actH;
        let pPlane = pIdx * planeStride;
        let pix00 = oy0 * u.tileW + ox0;
        let pix10 = pix00 + u.tileW;
${slopeLoad}${res00}        outBuf[pPlane + pix00] = ${act00};
        if (hasX1) {
${res01}          outBuf[pPlane + pix00 + 1u] = ${act01};
        }
        if (hasY1) {
${res10}          outBuf[pPlane + pix10] = ${act10};
          if (hasX1) {
${res11}            outBuf[pPlane + pix10 + 1u] = ${act11};
          }
        }
      }
    }
    workgroupBarrier();
  }`);
    }
  }

  return /* wgsl */ `${t.enable}
${TILE_PARAMS_STRUCT}

const C_IN_V4: u32 = ${cInV4}u;
const C_OUT_V4: u32 = ${cOutV4}u;
const Z_BLK: u32 = ${zBlk}u;
const WG_THREADS: u32 = ${wgThreads}u;

@group(0) @binding(0) var<uniform> u: TileParams;
@group(0) @binding(1) var<storage, read> inp: array<${t.V4}>;
@group(0) @binding(2) var<storage, read> params: array<${t.V4}>;
@group(0) @binding(3) var<storage, read_write> outBuf: array<${t.V4}>;
${resBinding}
var<workgroup> ldsIn: array<${t.V4}, ${ldsInElems}>;
var<workgroup> ldsV: array<${t.V4}, ${ldsVElems}>;

@compute @workgroup_size(${wgThreads}, 1, 1)
fn main(
  @builtin(local_invocation_index) tid: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let baseX = i32(u.actX + wid.x * 8u) - 1;
  let baseY = i32(u.actY + wid.y * 8u) - 1;
  let w = i32(u.tileW);
  let h = i32(u.tileH);
  let planeStride = u.tileW * u.tileH;

  let tGroup = tid & 3u;
  let pgFreq = tid >> 2u;
  let pGroup = pgFreq % ${pGroups}u;
  let freq = pgFreq / ${pGroups}u;
  let pBase = pGroup * 4u;

${accDecls.join("\n")}

  for (var z0 = 0u; z0 < C_IN_V4; z0 += Z_BLK) {
    let zCount = min(Z_BLK, C_IN_V4 - z0);
    let totalIn = zCount * 100u;
    for (var idx = tid; idx < totalIn; idx += WG_THREADS) {
      let zi = idx / 100u;
      let pixIdx = idx - zi * 100u;
      let py = pixIdx / 10u;
      let px = pixIdx - py * 10u;
      let sx = baseX + i32(px);
      let sy = baseY + i32(py);
      let inBounds = (sx >= 0 && sx < w && sy >= 0 && sy < h);
      let gPix = select(0u, u32(sy) * u.tileW + u32(sx), inBounds);
      ldsIn[idx] = select(${t.zeroV4}, inp[(z0 + zi) * planeStride + gPix], inBounds);
    }
    workgroupBarrier();

    // Cooperative B^T * d * B for all (tile in 0..15, zi in 0..zCount-1)
    let totalTx = zCount * 16u;
    if (tid < totalTx) {
      let tileIdx = tid & 15u;
      let zi = tid >> 4u;
      let tx = (tileIdx & 3u) * 2u;
      let ty = (tileIdx >> 2u) * 2u;
      let r0 = zi * 100u + ty * 10u + tx;
      let r1 = r0 + 10u;
      let r2 = r1 + 10u;
      let r3 = r2 + 10u;

      let d00 = ldsIn[r0]; let d01 = ldsIn[r0 + 1u]; let d02 = ldsIn[r0 + 2u]; let d03 = ldsIn[r0 + 3u];
      let d10 = ldsIn[r1]; let d11 = ldsIn[r1 + 1u]; let d12 = ldsIn[r1 + 2u]; let d13 = ldsIn[r1 + 3u];
      let d20 = ldsIn[r2]; let d21 = ldsIn[r2 + 1u]; let d22 = ldsIn[r2 + 2u]; let d23 = ldsIn[r2 + 3u];
      let d30 = ldsIn[r3]; let d31 = ldsIn[r3 + 1u]; let d32 = ldsIn[r3 + 2u]; let d33 = ldsIn[r3 + 3u];

      // Column transform: B^T * d
      let t00 = d00 - d20; let t01 = d01 - d21; let t02 = d02 - d22; let t03 = d03 - d23;
      let t10 = d10 + d20; let t11 = d11 + d21; let t12 = d12 + d22; let t13 = d13 + d23;
      let t20 = d20 - d10; let t21 = d21 - d11; let t22 = d22 - d12; let t23 = d23 - d13;
      let t30 = d10 - d30; let t31 = d11 - d31; let t32 = d12 - d32; let t33 = d13 - d33;

      // Row transform: (B^T * d) * B -> ldsV[(freq * Z_BLK + zi) * 16 + tileIdx]
      let fStride = Z_BLK * 16u;
      let zOff = zi * 16u + tileIdx;
      ldsV[0u * fStride + zOff] = t00 - t02;
      ldsV[1u * fStride + zOff] = t01 + t02;
      ldsV[2u * fStride + zOff] = t02 - t01;
      ldsV[3u * fStride + zOff] = t01 - t03;

      ldsV[4u * fStride + zOff] = t10 - t12;
      ldsV[5u * fStride + zOff] = t11 + t12;
      ldsV[6u * fStride + zOff] = t12 - t11;
      ldsV[7u * fStride + zOff] = t11 - t13;

      ldsV[8u * fStride + zOff] = t20 - t22;
      ldsV[9u * fStride + zOff] = t21 + t22;
      ldsV[10u * fStride + zOff] = t22 - t21;
      ldsV[11u * fStride + zOff] = t21 - t23;

      ldsV[12u * fStride + zOff] = t30 - t32;
      ldsV[13u * fStride + zOff] = t31 + t32;
      ldsV[14u * fStride + zOff] = t32 - t31;
      ldsV[15u * fStride + zOff] = t31 - t33;
    }
    workgroupBarrier();

    // Batched frequency GEMM: all WG_THREADS active (16 freqs x pGroups x 4 tile-lanes)
    for (var zi = 0u; zi < zCount; zi++) {
${gemmLines.join("\n")}
    }
    workgroupBarrier();
  }

${phase3Stages.join("\n")}
}
`;
}

/**
 * First 3x3 convolution: packed RGBA8 linear u32 buffer -> C_OUT_V4 planar vec4<F> buffer.
 */
export function buildConvIn3Shader({ cOutV4, activation = "none", leakySlope = 0.1, preluSlopes = null, useF16 = false }) {
  const t = types(useF16);
  const hasPrelu = activation === "prelu" && Boolean(preluSlopes);
  const preluOff = cOutV4 * 28;
  const act = activationExpr("acc", activation, leakySlope, t, hasPrelu ? `params[${preluOff}u + p]` : null);
  const rgbExpr = useF16
    ? "vec4<f16>(vec3<f16>(unpack4x8unorm(srcBuf[(u.srcY + u32(sy)) * u.fullW + (u.srcX + u32(sx))]).rgb), 0.0h)"
    : "vec4<f32>(unpack4x8unorm(srcBuf[(u.srcY + u32(sy)) * u.fullW + (u.srcX + u32(sx))]).rgb, 0.0)";

  const macLines = [];
  for (let ky = 0; ky < 3; ky++) {
    for (let kx = 0; kx < 3; kx++) {
      const kIdx = (ky * 3 + kx) * 3;
      macLines.push(
        `    acc += params[wBase + ${kIdx}u] * d${ky}_${kx}.x + params[wBase + ${kIdx + 1}u] * d${ky}_${kx}.y + params[wBase + ${kIdx + 2}u] * d${ky}_${kx}.z;`,
      );
    }
  }

  return /* wgsl */ `${t.enable}
${TILE_PARAMS_STRUCT}

const C_OUT_V4: u32 = ${cOutV4}u;
const TILE_W: u32 = ${TILE_W}u;
const TILE_H: u32 = ${TILE_H}u;

@group(0) @binding(0) var<uniform> u: TileParams;
@group(0) @binding(1) var<storage, read> srcBuf: array<u32>;
@group(0) @binding(2) var<storage, read> params: array<${t.V4}>;
@group(0) @binding(3) var<storage, read_write> outBuf: array<${t.V4}>;

var<workgroup> tile: array<${t.V4}, ${TILE_AREA}>;

@compute @workgroup_size(${WG_X}, ${WG_Y})
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let baseX = i32(u.actX + wid.x * ${WG_X}u) - 1;
  let baseY = i32(u.actY + wid.y * ${WG_Y}u) - 1;
  let w = i32(u.tileW);
  let h = i32(u.tileH);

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

  if (gid.x >= u.actW || gid.y >= u.actH) {
    return;
  }

  let r0 = lid.y * TILE_W + lid.x;
  let r1 = r0 + TILE_W;
  let r2 = r1 + TILE_W;
  let d0_0 = tile[r0]; let d0_1 = tile[r0 + 1u]; let d0_2 = tile[r0 + 2u];
  let d1_0 = tile[r1]; let d1_1 = tile[r1 + 1u]; let d1_2 = tile[r1 + 2u];
  let d2_0 = tile[r2]; let d2_1 = tile[r2 + 1u]; let d2_2 = tile[r2 + 2u];

  let ox = u.actX + gid.x;
  let oy = u.actY + gid.y;
  let planeStride = u.tileW * u.tileH;
  let outPix = oy * u.tileW + ox;

  for (var p = 0u; p < C_OUT_V4; p++) {
    var acc = params[p];
    let wBase = C_OUT_V4 + p * 27u;
${macLines.join("\n")}
    outBuf[p * planeStride + outPix] = ${act};
  }
}
`;
}

/**
 * Direct coalesced 3x3 convolution for small-channel layers (e.g. C3F8: C=8).
 * Keeps all C_OUT_V4 accumulators in registers so each input pixel in LDS is read once.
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
  const hasPrelu = activation === "prelu" && Boolean(preluSlopes);
  const preluOff = cOutV4 + cOutV4 * cInV4 * 36;
  const sharedElems = TILE_AREA * cInV4;
  const resBinding = residualAdd
    ? `@group(0) @binding(4) var<storage, read> resBuf: array<${t.V4}>;\n`
    : "";

  // When cOutV4 <= 4, hold all output vec4s in registers to avoid re-reading LDS
  let computeBody;
  if (cOutV4 <= 4) {
    const accDecls = [];
    const storeLines = [];
    for (let p = 0; p < cOutV4; p++) {
      accDecls.push(`  var acc${p} = params[${p}];`);
      const act = activationExpr(`acc${p}`, activation, leakySlope, t, hasPrelu ? `params[${preluOff + p}u]` : null);
      if (residualAdd) {
        storeLines.push(`  acc${p} += resBuf[${p}u * planeStride + outPix];`);
      }
      storeLines.push(`  outBuf[${p}u * planeStride + outPix] = ${act};`);
    }
    const macLines = [];
    for (let ky = 0; ky < 3; ky++) {
      for (let kx = 0; kx < 3; kx++) {
        const kOff = (ky * 3 + kx) * 4;
        macLines.push(`    {
      let v = tile[zTile + (lid.y + ${ky}u) * TILE_W + lid.x + ${kx}u];`);
        for (let p = 0; p < cOutV4; p++) {
          const pOff = cOutV4 + p * cInV4 * 36;
          macLines.push(
            `      let mOff${p} = ${pOff}u + zOff + ${kOff}u; acc${p} += ${t.M4}(params[mOff${p}], params[mOff${p} + 1u], params[mOff${p} + 2u], params[mOff${p} + 3u]) * v;`,
          );
        }
        macLines.push(`    }`);
      }
    }
    computeBody = `${accDecls.join("\n")}
  for (var z = 0u; z < C_IN_V4; z++) {
    let zTile = z * TILE_AREA;
    let zOff = z * 36u;
${macLines.join("\n")}
  }
${storeLines.join("\n")}`;
  } else {
    const act = activationExpr("acc", activation, leakySlope, t, hasPrelu ? `params[${preluOff}u + p]` : null);
    const resAddStmt = residualAdd ? `    acc += resBuf[p * planeStride + outPix];\n` : "";
    computeBody = `  for (var p = 0u; p < C_OUT_V4; p++) {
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
  }`;
  }

  return /* wgsl */ `${t.enable}
${TILE_PARAMS_STRUCT}

const C_IN_V4: u32 = ${cInV4}u;
const C_OUT_V4: u32 = ${cOutV4}u;
const TILE_W: u32 = ${TILE_W}u;
const TILE_H: u32 = ${TILE_H}u;
const TILE_AREA: u32 = ${TILE_AREA}u;

@group(0) @binding(0) var<uniform> u: TileParams;
@group(0) @binding(1) var<storage, read> inp: array<${t.V4}>;
@group(0) @binding(2) var<storage, read> params: array<${t.V4}>;
@group(0) @binding(3) var<storage, read_write> outBuf: array<${t.V4}>;
${resBinding}
var<workgroup> tile: array<${t.V4}, ${sharedElems}>;

@compute @workgroup_size(${WG_X}, ${WG_Y})
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let baseX = i32(u.actX + wid.x * ${WG_X}u) - 1;
  let baseY = i32(u.actY + wid.y * ${WG_Y}u) - 1;
  let w = i32(u.tileW);
  let h = i32(u.tileH);
  let planeStride = u.tileW * u.tileH;

  for (var ty = lid.y; ty < TILE_H; ty += ${WG_Y}u) {
    let sy = baseY + i32(ty);
    for (var tx = lid.x; tx < TILE_W; tx += ${WG_X}u) {
      let sx = baseX + i32(tx);
      let inBounds = (sx >= 0 && sx < w && sy >= 0 && sy < h);
      let pix = select(0u, u32(sy) * u.tileW + u32(sx), inBounds);
      let tOff = ty * TILE_W + tx;
      for (var z = 0u; z < C_IN_V4; z++) {
        tile[z * TILE_AREA + tOff] = select(${t.zeroV4}, inp[z * planeStride + pix], inBounds);
      }
    }
  }
  workgroupBarrier();

  if (gid.x >= u.actW || gid.y >= u.actH) {
    return;
  }

  let ox = u.actX + gid.x;
  let oy = u.actY + gid.y;
  let outPix = oy * u.tileW + ox;

${computeBody}
}
`;
}

/**
 * Fused final pass for RGB 2x or 4x PixelShuffle:
 *   1. Loads input features (Z-chunked to stay <= 16 KB LDS) into shared memory
 *   2. Runs F -> 12 (2x) or F -> 48 (4x) 3x3 conv on ONLY valid tile pixels
 *   3. Computes separable shared-memory Catmull-Rom or bilinear RGB skip from linear srcBuf,
 *      preserves alpha, packs via pack4x8unorm, and writes directly to stitched linear outBuf.
 */
export function buildFinalD2SRgbOutShader({
  cInV4,
  scale = 2,
  inputSkip = true,
  skipMode = "bilinear",
  fuseSkip = false,
  useF16 = false,
}) {
  if (scale !== 2 && scale !== 4) {
    throw new Error(`Unsupported scale: ${scale}. Expected 2 or 4.`);
  }
  if (skipMode !== "bilinear" && skipMode !== "catmull_rom") {
    throw new Error(`Unsupported skipMode: ${skipMode}. Expected "bilinear" or "catmull_rom".`);
  }
  const t = types(useF16);
  const srcPad = skipMode === "catmull_rom" ? 2 : 1;
  const srcTileW = WG_X + srcPad * 2;
  const srcTileH = WG_Y + srcPad * 2;
  const srcTileArea = srcTileW * srcTileH;
  const srcTileBytes = srcTileArea * 16;
  const vec4Bytes = useF16 ? 8 : 16;
  const maxZBlk = Math.max(1, Math.floor((16384 - srcTileBytes) / (TILE_AREA * vec4Bytes)));
  const zBlk = Math.min(cInV4, maxZBlk);
  const sharedElems = TILE_AREA * zBlk;

  const skipExpr = inputSkip ? " + baseRgba.rgb" : "";
  const cast3 = useF16
    ? "vec3<f32>(f32(rVal), f32(gVal), f32(bVal))"
    : "vec3<f32>(rVal, gVal, bVal)";
  const skipBufBinding = fuseSkip ? `@group(0) @binding(5) var<storage, read> skipBuf: array<${t.V4}>;\n` : "";
  const tileLoadExpr = fuseSkip ? "mixBuf[idx] + skipBuf[idx]" : "mixBuf[idx]";

  let skipAndWriteBody;
  if (skipMode === "bilinear") {
    if (scale === 2) {
      skipAndWriteBody = `
  let sr0 = lid.y * ${srcTileW}u + lid.x;
  let sr1 = sr0 + ${srcTileW}u;
  let sr2 = sr1 + ${srcTileW}u;
  let h00 = srcTile[sr0] * 0.25 + srcTile[sr0 + 1u] * 0.75;
  let h01 = srcTile[sr0 + 1u] * 0.75 + srcTile[sr0 + 2u] * 0.25;
  let h10 = srcTile[sr1] * 0.25 + srcTile[sr1 + 1u] * 0.75;
  let h11 = srcTile[sr1 + 1u] * 0.75 + srcTile[sr1 + 2u] * 0.25;
  let h20 = srcTile[sr2] * 0.25 + srcTile[sr2 + 1u] * 0.75;
  let h21 = srcTile[sr2 + 1u] * 0.75 + srcTile[sr2 + 2u] * 0.25;

  let ox = (u.dstX + gid.x) * 2u;
  let oy = (u.dstY + gid.y) * 2u;
  let row0 = oy * u.outW + ox;
  let row1 = row0 + u.outW;
  outBuf[row0] = packOut(acc0.x, acc1.x, acc2.x, h00 * 0.25 + h10 * 0.75);
  outBuf[row0 + 1u] = packOut(acc0.y, acc1.y, acc2.y, h01 * 0.25 + h11 * 0.75);
  outBuf[row1] = packOut(acc0.z, acc1.z, acc2.z, h10 * 0.75 + h20 * 0.25);
  outBuf[row1 + 1u] = packOut(acc0.w, acc1.w, acc2.w, h11 * 0.75 + h21 * 0.25);`;
    } else {
      skipAndWriteBody = `
  let sr0 = lid.y * ${srcTileW}u + lid.x;
  let sr1 = sr0 + ${srcTileW}u;
  let sr2 = sr1 + ${srcTileW}u;
  let h00 = srcTile[sr0] * 0.375 + srcTile[sr0 + 1u] * 0.625;
  let h01 = srcTile[sr0] * 0.125 + srcTile[sr0 + 1u] * 0.875;
  let h02 = srcTile[sr0 + 1u] * 0.875 + srcTile[sr0 + 2u] * 0.125;
  let h03 = srcTile[sr0 + 1u] * 0.625 + srcTile[sr0 + 2u] * 0.375;

  let h10 = srcTile[sr1] * 0.375 + srcTile[sr1 + 1u] * 0.625;
  let h11 = srcTile[sr1] * 0.125 + srcTile[sr1 + 1u] * 0.875;
  let h12 = srcTile[sr1 + 1u] * 0.875 + srcTile[sr1 + 2u] * 0.125;
  let h13 = srcTile[sr1 + 1u] * 0.625 + srcTile[sr1 + 2u] * 0.375;

  let h20 = srcTile[sr2] * 0.375 + srcTile[sr2 + 1u] * 0.625;
  let h21 = srcTile[sr2] * 0.125 + srcTile[sr2 + 1u] * 0.875;
  let h22 = srcTile[sr2 + 1u] * 0.875 + srcTile[sr2 + 2u] * 0.125;
  let h23 = srcTile[sr2 + 1u] * 0.625 + srcTile[sr2 + 2u] * 0.375;

  let ox = (u.dstX + gid.x) * 4u;
  let oy = (u.dstY + gid.y) * 4u;
  let row0 = oy * u.outW + ox;
  let row1 = row0 + u.outW;
  let row2 = row1 + u.outW;
  let row3 = row2 + u.outW;

  outBuf[row0] = packOut(acc0.x, acc4.x, acc8.x, h00 * 0.375 + h10 * 0.625);
  outBuf[row0 + 1u] = packOut(acc0.y, acc4.y, acc8.y, h01 * 0.375 + h11 * 0.625);
  outBuf[row0 + 2u] = packOut(acc0.z, acc4.z, acc8.z, h02 * 0.375 + h12 * 0.625);
  outBuf[row0 + 3u] = packOut(acc0.w, acc4.w, acc8.w, h03 * 0.375 + h13 * 0.625);

  outBuf[row1] = packOut(acc1.x, acc5.x, acc9.x, h00 * 0.125 + h10 * 0.875);
  outBuf[row1 + 1u] = packOut(acc1.y, acc5.y, acc9.y, h01 * 0.125 + h11 * 0.875);
  outBuf[row1 + 2u] = packOut(acc1.z, acc5.z, acc9.z, h02 * 0.125 + h12 * 0.875);
  outBuf[row1 + 3u] = packOut(acc1.w, acc5.w, acc9.w, h03 * 0.125 + h13 * 0.875);

  outBuf[row2] = packOut(acc2.x, acc6.x, acc10.x, h10 * 0.875 + h20 * 0.125);
  outBuf[row2 + 1u] = packOut(acc2.y, acc6.y, acc10.y, h11 * 0.875 + h21 * 0.125);
  outBuf[row2 + 2u] = packOut(acc2.z, acc6.z, acc10.z, h12 * 0.875 + h22 * 0.125);
  outBuf[row2 + 3u] = packOut(acc2.w, acc6.w, acc10.w, h13 * 0.875 + h23 * 0.125);

  outBuf[row3] = packOut(acc3.x, acc7.x, acc11.x, h10 * 0.625 + h20 * 0.375);
  outBuf[row3 + 1u] = packOut(acc3.y, acc7.y, acc11.y, h11 * 0.625 + h21 * 0.375);
  outBuf[row3 + 2u] = packOut(acc3.z, acc7.z, acc11.z, h12 * 0.625 + h22 * 0.375);
  outBuf[row3 + 3u] = packOut(acc3.w, acc7.w, acc11.w, h13 * 0.625 + h23 * 0.375);`;
    }
  } else if (scale === 2) {
    const w75 = catmullRomWeightsExact(0.75);
    const w25 = catmullRomWeightsExact(0.25);
    const f = (v) => v.toFixed(8);
    const hRows = [];
    for (let r = 0; r < 5; r++) {
      hRows.push(`  let sr${r} = (lid.y + ${r}u) * ${srcTileW}u + lid.x;`);
      hRows.push(
        `  let h${r}_0 = srcTile[sr${r}] * ${f(w75[0])} + srcTile[sr${r} + 1u] * ${f(w75[1])} + srcTile[sr${r} + 2u] * ${f(w75[2])} + srcTile[sr${r} + 3u] * ${f(w75[3])};`,
      );
      hRows.push(
        `  let h${r}_1 = srcTile[sr${r} + 1u] * ${f(w25[0])} + srcTile[sr${r} + 2u] * ${f(w25[1])} + srcTile[sr${r} + 3u] * ${f(w25[2])} + srcTile[sr${r} + 4u] * ${f(w25[3])};`,
      );
    }
    skipAndWriteBody = `
${hRows.join("\n")}
  let ox = (u.dstX + gid.x) * 2u;
  let oy = (u.dstY + gid.y) * 2u;
  let row0 = oy * u.outW + ox;
  let row1 = row0 + u.outW;
  outBuf[row0] = packOut(acc0.x, acc1.x, acc2.x, h0_0 * ${f(w75[0])} + h1_0 * ${f(w75[1])} + h2_0 * ${f(w75[2])} + h3_0 * ${f(w75[3])});
  outBuf[row0 + 1u] = packOut(acc0.y, acc1.y, acc2.y, h0_1 * ${f(w75[0])} + h1_1 * ${f(w75[1])} + h2_1 * ${f(w75[2])} + h3_1 * ${f(w75[3])});
  outBuf[row1] = packOut(acc0.z, acc1.z, acc2.z, h1_0 * ${f(w25[0])} + h2_0 * ${f(w25[1])} + h3_0 * ${f(w25[2])} + h4_0 * ${f(w25[3])});
  outBuf[row1 + 1u] = packOut(acc0.w, acc1.w, acc2.w, h1_1 * ${f(w25[0])} + h2_1 * ${f(w25[1])} + h3_1 * ${f(w25[2])} + h4_1 * ${f(w25[3])});`;
  } else {
    const phases = [
      { w: catmullRomWeightsExact(0.625), shift: 0 },
      { w: catmullRomWeightsExact(0.875), shift: 0 },
      { w: catmullRomWeightsExact(0.125), shift: 1 },
      { w: catmullRomWeightsExact(0.375), shift: 1 },
    ];
    const f = (v) => v.toFixed(8);
    const lines = [];
    for (let r = 0; r < 5; r++) {
      lines.push(`  let sr${r} = (lid.y + ${r}u) * ${srcTileW}u + lid.x;`);
      lines.push(
        `  let p${r}_0 = srcTile[sr${r}]; let p${r}_1 = srcTile[sr${r} + 1u]; let p${r}_2 = srcTile[sr${r} + 2u]; let p${r}_3 = srcTile[sr${r} + 3u]; let p${r}_4 = srcTile[sr${r} + 4u];`,
      );
      for (let dx = 0; dx < 4; dx++) {
        const { w, shift } = phases[dx];
        lines.push(
          `  let h${r}_${dx} = p${r}_${shift} * ${f(w[0])} + p${r}_${shift + 1} * ${f(w[1])} + p${r}_${shift + 2} * ${f(w[2])} + p${r}_${shift + 3} * ${f(w[3])};`,
        );
      }
    }
    lines.push(`  let ox = (u.dstX + gid.x) * 4u;`);
    lines.push(`  let oy = (u.dstY + gid.y) * 4u;`);
    lines.push(`  let row0 = oy * u.outW + ox;`);
    lines.push(`  let row1 = row0 + u.outW;`);
    lines.push(`  let row2 = row1 + u.outW;`);
    lines.push(`  let row3 = row2 + u.outW;`);
    const comps = ["x", "y", "z", "w"];
    for (let dy = 0; dy < 4; dy++) {
      const { w, shift } = phases[dy];
      for (let dx = 0; dx < 4; dx++) {
        const c = comps[dx];
        const bExpr = `h${shift}_${dx} * ${f(w[0])} + h${shift + 1}_${dx} * ${f(w[1])} + h${shift + 2}_${dx} * ${f(w[2])} + h${shift + 3}_${dx} * ${f(w[3])}`;
        lines.push(`  outBuf[row${dy} + ${dx}u] = packOut(acc${dy}.${c}, acc${4 + dy}.${c}, acc${8 + dy}.${c}, ${bExpr});`);
      }
    }
    skipAndWriteBody = "\n" + lines.join("\n");
  }

  const outV4 = scale === 2 ? 3 : 12;
  const accDecls = [];
  const baseDecls = [];
  const macStmts = [];
  for (let p = 0; p < outV4; p++) {
    accDecls.push(`  var acc${p} = params[${p}];`);
    baseDecls.push(`  let b${p} = ${outV4}u + strideP * ${p}u;`);
    macStmts.push(
      `          acc${p} += ${t.M4}(params[b${p} + kOff], params[b${p} + kOff + 1u], params[b${p} + kOff + 2u], params[b${p} + kOff + 3u]) * v;`,
    );
  }

  return /* wgsl */ `${t.enable}
${TILE_PARAMS_STRUCT}

const C_IN_V4: u32 = ${cInV4}u;
const Z_BLK: u32 = ${zBlk}u;
const TILE_W: u32 = ${TILE_W}u;
const TILE_H: u32 = ${TILE_H}u;
const TILE_AREA: u32 = ${TILE_AREA}u;
const SRC_TILE_W: u32 = ${srcTileW}u;
const SRC_TILE_H: u32 = ${srcTileH}u;

@group(0) @binding(0) var<uniform> u: TileParams;
@group(0) @binding(1) var<storage, read> mixBuf: array<${t.V4}>;
@group(0) @binding(2) var<storage, read> params: array<${t.V4}>;
@group(0) @binding(3) var<storage, read> srcBuf: array<u32>;
@group(0) @binding(4) var<storage, read_write> outBuf: array<u32>;
${skipBufBinding}
var<workgroup> tile: array<${t.V4}, ${sharedElems}>;
var<workgroup> srcTile: array<vec4<f32>, ${srcTileArea}>;

fn packOut(rVal: ${t.F}, gVal: ${t.F}, bVal: ${t.F}, baseRgba: vec4<f32>) -> u32 {
  let resRgb = ${cast3};
  let rgbOut = clamp(resRgb${skipExpr}, vec3<f32>(0.0), vec3<f32>(1.0));
  let aOut = clamp(baseRgba.a, 0.0, 1.0);
  return pack4x8unorm(vec4<f32>(rgbOut, aOut));
}

@compute @workgroup_size(${WG_X}, ${WG_Y})
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let baseX = i32(u.actX + wid.x * ${WG_X}u) - 1;
  let baseY = i32(u.actY + wid.y * ${WG_Y}u) - 1;
  let w = i32(u.tileW);
  let h = i32(u.tileH);
  let planeStride = u.tileW * u.tileH;
  let inAct = (gid.x < u.actW && gid.y < u.actH);

${accDecls.join("\n")}
  let strideP = C_IN_V4 * 36u;
${baseDecls.join("\n")}

  for (var z0 = 0u; z0 < C_IN_V4; z0 += Z_BLK) {
    let zCount = min(Z_BLK, C_IN_V4 - z0);
    for (var ty = lid.y; ty < TILE_H; ty += ${WG_Y}u) {
      let sy = baseY + i32(ty);
      for (var tx = lid.x; tx < TILE_W; tx += ${WG_X}u) {
        let sx = baseX + i32(tx);
        let inBounds = (sx >= 0 && sx < w && sy >= 0 && sy < h);
        let pix = select(0u, u32(sy) * u.tileW + u32(sx), inBounds);
        let tOff = ty * TILE_W + tx;
        for (var zi = 0u; zi < zCount; zi++) {
          let idx = (z0 + zi) * planeStride + pix;
          tile[zi * TILE_AREA + tOff] = select(${t.zeroV4}, ${tileLoadExpr}, inBounds);
        }
      }
    }
    workgroupBarrier();

    if (inAct) {
      for (var zi = 0u; zi < zCount; zi++) {
        let zTile = zi * TILE_AREA;
        let zOff = (z0 + zi) * 36u;
        for (var ky = 0u; ky < 3u; ky++) {
          let rowBase = zTile + (lid.y + ky) * TILE_W + lid.x;
          for (var kx = 0u; kx < 3u; kx++) {
            let v = tile[rowBase + kx];
            let kOff = zOff + (ky * 3u + kx) * 4u;
${macStmts.join("\n")}
          }
        }
      }
    }
    workgroupBarrier();
  }

  let sBaseX = i32(u.actX + wid.x * ${WG_X}u) - ${srcPad};
  let sBaseY = i32(u.actY + wid.y * ${WG_Y}u) - ${srcPad};
  let maxX = w - 1;
  let maxY = h - 1;
  for (var ty = lid.y; ty < SRC_TILE_H; ty += ${WG_Y}u) {
    let sy = clamp(sBaseY + i32(ty), 0, maxY);
    for (var tx = lid.x; tx < SRC_TILE_W; tx += ${WG_X}u) {
      let sx = clamp(sBaseX + i32(tx), 0, maxX);
      srcTile[ty * SRC_TILE_W + tx] = unpack4x8unorm(srcBuf[(u.srcY + u32(sy)) * u.fullW + (u.srcX + u32(sx))]);
    }
  }
  workgroupBarrier();

  if (!inAct) {
    return;
  }

${skipAndWriteBody}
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
