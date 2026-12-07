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
  return cInV4 >= 4 && cOutV4 >= 4 && cOutV4 % 4 === 0;
}

export function denseDispatchConfig({ cInV4, cOutV4, useF16 }) {
  if (useWinogradF23({ cInV4, cOutV4 })) {
    // 4 waves (256 threads), each wave handles 4 frequencies x pBlk output vec4s:
    // f16: pBlk=cOutV4 for cOutV4<=12 (C4F32: 8, R6F48: 12 -> gz=1, single inp load!)
    // f32: pBlk=4 (16 vec4<f32>=64 VGPRs -> gz=2 for C4F32, gz=3 for R6F48)
    const pBlk = useF16 ? (cOutV4 <= 12 ? cOutV4 : cOutV4 % 6 === 0 ? 6 : 4) : 4;
    return {
      outTileX: 16,
      outTileY: 16,
      pBlk,
      gz: cOutV4 / pBlk,
      winograd: true,
    };
  }
  return { outTileX: WG_X, outTileY: WG_Y, gz: 1, winograd: false };
}

export function in3DispatchConfig() {
  return { outTileX: WG_X, outTileY: WG_Y, gz: 1 };
}

export function d2sDispatchConfig({ cInV4 = 0, scale = 2, skipMode = "bilinear", useF16 = false, maxWorkgroupStorageBytes = 16384 } = {}) {
  if (useWinogradD2S({ cInV4, scale, skipMode, useF16, maxWorkgroupStorageBytes })) {
    return { outTileX: 16, outTileY: 16, gz: 1, winograd: true };
  }
  return { outTileX: WG_X, outTileY: WG_Y, gz: 1, winograd: false };
}

/**
 * Returns true if features_d2s qualifies for fused Winograd F(2x2, 3x3) + PixelShuffle + skip.
 * Used for 2x wide layers (cOutV4=3: fits in 1 register pass with zero spills); 4x wide layers
 * (cOutV4=12) use direct coalesced vec4<u32> stores to avoid multi-pass input reloads and VGPR spill.
 */
export function useWinogradD2S({ cInV4, scale = 2, skipMode = "bilinear", useF16 = false, maxWorkgroupStorageBytes = 16384 }) {
  if (cInV4 < 4 || scale !== 2) return false;
  const vec4Bytes = useF16 ? 8 : 16;
  const srcPad = skipMode === "catmull_rom" ? 2 : 1;
  const srcTileBytes = (16 + srcPad * 2) * (16 + srcPad * 2) * 16;
  const minLdsBytes = 1024 * vec4Bytes;
  return minLdsBytes + srcTileBytes <= maxWorkgroupStorageBytes;
}

/**
 * Wave64-Uniform Single-Pass Winograd F(2x2, 3x3) Convolution Shader.
 *
 * Workgroup: (64, 4, 1) = 256 threads (4 wave64s on RDNA2 / 8 warps on NVIDIA).
 *   - lid.x (0..63): 64 spatial 2x2 tiles covering a 16x16 output pixel block (18x18 input patch).
 *   - lid.y (0..3): frequency row group `w` owning frequencies `w*4 .. w*4+3`!
 *   - Phase 1 + 2 FUSED: Wave `w` reads ONLY the 2 rows of `ldsIn` needed for row `w` of B^T*d,
 *     computes `v0..v3` in registers (ZERO ldsV, ZERO intermediate barrier!), and immediately
 *     multiplies by `U[freq][z][p]` across all `pBlk` output channels.
 *   - Every lane in a wave64 shares the exact same (wid.z, z, freq, p) -> 100% scalar-cache
 *     broadcast weight loads!
 *   - Phase 3 reuses the same shared memory (`lds`, <= 16 KB) for A^T*M*A with all 4 waves
 *     cooperating on the 4 output subpixels (y00, y01, y10, y11).
 *
 * Weight buffer layout (`params`, array<vec4<F>>):
 *   [0 .. C_OUT_V4): biases
 *   [C_OUT_V4 .. C_OUT_V4 + 16 * C_IN_V4 * C_OUT_V4 * 4): U[wave][pGroup][z][fk][pi][col0..3]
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
  useSubgroups = false,
  maxWorkgroupStorageBytes = 16384,
}) {
  const t = types(useF16);
  const { pBlk, gz } = denseDispatchConfig({ cInV4, cOutV4, useF16 });
  const vec4Bytes = useF16 ? 8 : 16;
  const zBlk = Math.min(cInV4, maxWorkgroupStorageBytes >= 4 * 324 * vec4Bytes ? 4 : 2);
  // Batch 2 output channels per Phase-3 barrier in f16 (16 KB LDS); keep b=1 in f32 (<= 20.7 KB LDS)
  // so f32 retains 3 WGs/CU occupancy instead of dropping to 2 WGs/CU at 32 KB LDS.
  const p3Batch = useF16 && pBlk % 2 === 0 && maxWorkgroupStorageBytes >= 2048 * vec4Bytes ? 2 : 1;
  const ldsElems = Math.max(zBlk * 324, p3Batch * 1024);
  const hasPrelu = activation === "prelu" && Boolean(preluSlopes);
  const preluOff = cOutV4 + 16 * cInV4 * cOutV4 * 4;
  const resBinding = residualAdd
    ? `@group(0) @binding(4) var<storage, read> resBuf: array<${t.V4}>;\n`
    : "";
  const enableHeader = `${t.enable}${useSubgroups ? "enable subgroups;\n" : ""}`;
  // 1D @workgroup_size(256, 1, 1) with subgroup_id * subgroup_size + subgroup_invocation_id
  // is a WGSL-spec-guaranteed bijection on 0..255 for all power-of-2 subgroup sizes <= 64
  // (including 2D-tiled / quad-scheduled GPUs like Apple Metal), keeping wave strictly
  // subgroup-uniform so compilers promote wave & weight addresses to SGPRs.
  const entryParams = useSubgroups
    ? `  @builtin(subgroup_id) sgId: u32,
  @builtin(subgroup_size) sgSize: u32,
  @builtin(subgroup_invocation_id) sgLane: u32,
  @builtin(workgroup_id) wid: vec3<u32>,`
    : `  @builtin(local_invocation_index) lidx: u32,
  @builtin(workgroup_id) wid: vec3<u32>,`;
  const threadIndexSetup = useSubgroups
    ? `  let sgBase = sgId * sgSize;
  let lidx = sgBase + sgLane;
  let wave = subgroupBroadcastFirst(sgBase >> 6u);
  let lane = lidx & 63u;`
    : `  let wave = lidx >> 6u;
  let lane = lidx & 63u;`;

  const accDecls = [];
  for (let pi = 0; pi < pBlk; pi++) {
    accDecls.push(
      `  var m0_${pi} = ${t.zeroV4}; var m1_${pi} = ${t.zeroV4}; var m2_${pi} = ${t.zeroV4}; var m3_${pi} = ${t.zeroV4};`,
    );
  }

  const zWeightStrideV4 = 4 * pBlk * 4;
  const waveGroupStrideV4 = cInV4 * zWeightStrideV4;
  const macLines = [];
  for (let fk = 0; fk < 4; fk++) {
    for (let pi = 0; pi < pBlk; pi++) {
      const off = (fk * pBlk + pi) * 4;
      macLines.push(
        `        m${fk}_${pi} += ${t.M4}(params[wZ + ${off}u], params[wZ + ${off + 1}u], params[wZ + ${off + 2}u], params[wZ + ${off + 3}u]) * v${fk};`,
      );
    }
  }

  const slopeLoad = hasPrelu ? `        let slope = params[${preluOff}u + pIdx];\n` : "";
  const act = activationExpr("val", activation, leakySlope, t, hasPrelu ? "slope" : null);
  const resAdd = residualAdd ? `        val += resBuf[pPlane + gPix];\n` : "";

  const phase3Blocks = [];
  for (let pb = 0; pb < pBlk; pb += p3Batch) {
    const storeLds = [];
    const writeOut = [];
    for (let bi = 0; bi < p3Batch; bi++) {
      const pi = pb + bi;
      const bOff = bi * 1024;
      storeLds.push(
        `    lds[${bOff}u + (f0 + 0u) * 64u + lane] = m0_${pi};`,
        `    lds[${bOff}u + (f0 + 1u) * 64u + lane] = m1_${pi};`,
        `    lds[${bOff}u + (f0 + 2u) * 64u + lane] = m2_${pi};`,
        `    lds[${bOff}u + (f0 + 3u) * 64u + lane] = m3_${pi};`,
      );
      writeOut.push(`      {
        let pIdx = pBase + ${pi}u;
        let bOff = ${bOff}u + p3Tile;
        var val: ${t.V4};
        if (p3SubY == 0u) {
          let sEnd = lds[bOff + (0u + p3CEnd) * 64u] + lds[bOff + (4u + p3CEnd) * 64u] + lds[bOff + (8u + p3CEnd) * 64u];
          let s1 = lds[bOff + 1u * 64u] + lds[bOff + 5u * 64u] + lds[bOff + 9u * 64u];
          let s2 = lds[bOff + 2u * 64u] + lds[bOff + 6u * 64u] + lds[bOff + 10u * 64u];
          val = select(sEnd + s1 + s2, s1 - s2 - sEnd, p3SubX == 1u) + params[pIdx];
        } else {
          let sEnd = lds[bOff + (4u + p3CEnd) * 64u] - lds[bOff + (8u + p3CEnd) * 64u] - lds[bOff + (12u + p3CEnd) * 64u];
          let s1 = lds[bOff + 5u * 64u] - lds[bOff + 9u * 64u] - lds[bOff + 13u * 64u];
          let s2 = lds[bOff + 6u * 64u] - lds[bOff + 10u * 64u] - lds[bOff + 14u * 64u];
          val = select(sEnd + s1 + s2, s1 - s2 - sEnd, p3SubX == 1u) + params[pIdx];
        }
        let pPlane = pIdx * planeStride;
${slopeLoad}${resAdd}        outBuf[pPlane + gPix] = ${act};
      }`);
    }
    const trailingBarrier = pb + p3Batch < pBlk ? "\n    workgroupBarrier();" : "";
    phase3Blocks.push(`  {
${storeLds.join("\n")}
    workgroupBarrier();
    if (p3InAct) {
${writeOut.join("\n")}
    }${trailingBarrier}
  }`);
  }

  return /* wgsl */ `${enableHeader}
${TILE_PARAMS_STRUCT}

const C_IN_V4: u32 = ${cInV4}u;
const C_OUT_V4: u32 = ${cOutV4}u;
const Z_BLK: u32 = ${zBlk}u;

@group(0) @binding(0) var<uniform> u: TileParams;
@group(0) @binding(1) var<storage, read> inp: array<${t.V4}>;
@group(0) @binding(2) var<storage, read> params: array<${t.V4}>;
@group(0) @binding(3) var<storage, read_write> outBuf: array<${t.V4}>;
${resBinding}
var<workgroup> lds: array<${t.V4}, ${ldsElems}>;

@compute @workgroup_size(256, 1, 1)
fn main(
${entryParams}
) {
${threadIndexSetup}
  let f0 = wave * 4u;
  let pBase = wid.z * ${pBlk}u;

  let baseX = i32(u.actX + wid.x * 16u) - 1 - i32((u.srcX + u.actX) & 1u);
  let baseY = i32(u.actY + wid.y * 16u) - 1 - i32((u.srcY + u.actY) & 1u);
  let parX = i32((u.srcX + u.actX) & 1u);
  let parY = i32((u.srcY + u.actY) & 1u);
  let w = i32(u.tileW);
  let h = i32(u.tileH);
  let planeStride = u.tileW * u.tileH;

  let tx = lane & 7u;
  let ty = lane >> 3u;
  let gx0 = i32(wid.x * 16u + tx * 2u) - parX;
  let gy0 = i32(wid.y * 16u + ty * 2u) - parY;
  let inAct = (gx0 + 1 >= 0 && gx0 < i32(u.actW) && gy0 + 1 >= 0 && gy0 < i32(u.actH));

  // Each wave reads ONLY the 2 input rows needed for its B^T*d row!
  let rOff0 = (ty * 2u) * 18u + tx * 2u;
  let rA = select(select(rOff0 + 18u, rOff0 + 36u, wave == 2u), rOff0, wave == 0u);
  let rB = select(select(rOff0 + 36u, rOff0 + 18u, wave == 2u), rOff0 + 54u, wave == 3u);
  let isAdd = (wave == 1u);

${accDecls.join("\n")}

  let wWaveBase = C_OUT_V4 + (wave * ${gz}u + wid.z) * ${waveGroupStrideV4}u;

  for (var z0 = 0u; z0 < C_IN_V4; z0 += Z_BLK) {
    let zCount = min(Z_BLK, C_IN_V4 - z0);
    let totalIn = zCount * 324u;
    for (var idx = lidx; idx < totalIn; idx += 256u) {
      let zi = idx / 324u;
      let pixIdx = idx - zi * 324u;
      let py = pixIdx / 18u;
      let px = pixIdx - py * 18u;
      let sx = baseX + i32(px);
      let sy = baseY + i32(py);
      let inBounds = (sx >= 0 && sx < w && sy >= 0 && sy < h);
      let gPix = select(0u, u32(sy) * u.tileW + u32(sx), inBounds);
      lds[idx] = select(${t.zeroV4}, inp[(z0 + zi) * planeStride + gPix], inBounds);
    }
    workgroupBarrier();

    if (inAct) {
      for (var zi = 0u; zi < zCount; zi++) {
        let zTile = zi * 324u;
        let a0 = lds[zTile + rA];      let a1 = lds[zTile + rA + 1u];
        let a2 = lds[zTile + rA + 2u]; let a3 = lds[zTile + rA + 3u];
        let b0 = lds[zTile + rB];      let b1 = lds[zTile + rB + 1u];
        let b2 = lds[zTile + rB + 2u]; let b3 = lds[zTile + rB + 3u];

        // wave 0: d0-d2, wave 1: d1+d2, wave 2: d2-d1, wave 3: d1-d3
        let t0 = select(a0 - b0, a0 + b0, isAdd);
        let t1 = select(a1 - b1, a1 + b1, isAdd);
        let t2 = select(a2 - b2, a2 + b2, isAdd);
        let t3 = select(a3 - b3, a3 + b3, isAdd);

        let v0 = t0 - t2;
        let v1 = t1 + t2;
        let v2 = t2 - t1;
        let v3 = t1 - t3;

        let wZ = wWaveBase + (z0 + zi) * ${zWeightStrideV4}u;
${macLines.join("\n")}
      }
    }
    workgroupBarrier();
  }

  // Coalesced Phase-3 pixel mapping: 16 consecutive lanes write 16 contiguous pixels per row,
  // with p3SubY wave-uniform (zero branch divergence across all 64 lanes).
  let p3SubY = wave >> 1u;
  let p3Ty = (wave & 1u) * 4u + (lane >> 4u);
  let p3OxL = lane & 15u;
  let p3SubX = p3OxL & 1u;
  let p3CEnd = select(0u, 3u, p3SubX == 1u);
  let p3Tile = p3Ty * 8u + (p3OxL >> 1u);
  let p3Ox = i32(wid.x * 16u + p3OxL) - parX;
  let p3Oy = i32(wid.y * 16u + p3Ty * 2u + p3SubY) - parY;
  let p3InAct = (p3Ox >= 0 && p3Ox < i32(u.actW) && p3Oy >= 0 && p3Oy < i32(u.actH));
  let gPix = select(0u, (u.actY + u32(p3Oy)) * u.tileW + (u.actX + u32(p3Ox)), p3InAct);

${phase3Blocks.join("\n")}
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

  const outVecType = scale === 2 ? "vec2<u32>" : "vec4<u32>";
  const skipAndWriteBody = buildD2SSkipAndWriteBody({
    scale,
    skipMode,
    srcTileW,
    lxExpr: "lid.x",
    lyExpr: "lid.y",
    oxExpr: "gid.x",
    oyExpr: "gid.y",
  });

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
@group(0) @binding(4) var<storage, read_write> outBuf: array<${outVecType}>;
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
        let r0 = zTile + lid.y * TILE_W + lid.x;
        let r1 = r0 + TILE_W;
        let r2 = r1 + TILE_W;
${(() => {
  const unrolled = [];
  for (let ky = 0; ky < 3; ky++) {
    for (let kx = 0; kx < 3; kx++) {
      const kOff = (ky * 3 + kx) * 4;
      unrolled.push(`        {`);
      unrolled.push(`          let v = tile[r${ky} + ${kx}u];`);
      unrolled.push(`          let kOff = zOff + ${kOff}u;`);
      unrolled.push(...macStmts);
      unrolled.push(`        }`);
    }
  }
  return unrolled.join("\n");
})()}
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

function buildD2SSkipAndWriteBody({ scale, skipMode, srcTileW, lxExpr, lyExpr, oxExpr, oyExpr }) {
  // Vectorized coalesced stores: outW and ox are guaranteed multiples of scale (2 -> vec2<u32>, 4 -> vec4<u32>).
  if (skipMode === "bilinear") {
    if (scale === 2) {
      return `
  let sr0 = ${lyExpr} * ${srcTileW}u + ${lxExpr};
  let sr1 = sr0 + ${srcTileW}u;
  let sr2 = sr1 + ${srcTileW}u;
  let h00 = srcTile[sr0] * 0.25 + srcTile[sr0 + 1u] * 0.75;
  let h01 = srcTile[sr0 + 1u] * 0.75 + srcTile[sr0 + 2u] * 0.25;
  let h10 = srcTile[sr1] * 0.25 + srcTile[sr1 + 1u] * 0.75;
  let h11 = srcTile[sr1 + 1u] * 0.75 + srcTile[sr1 + 2u] * 0.25;
  let h20 = srcTile[sr2] * 0.25 + srcTile[sr2 + 1u] * 0.75;
  let h21 = srcTile[sr2 + 1u] * 0.75 + srcTile[sr2 + 2u] * 0.25;

  let ox2 = u.dstX + ${oxExpr};
  let oy = (u.dstY + ${oyExpr}) * 2u;
  let outW2 = u.outW >> 1u;
  let row0 = oy * outW2 + ox2;
  let row1 = row0 + outW2;
  outBuf[row0] = vec2<u32>(
    packOut(acc0.x, acc1.x, acc2.x, h00 * 0.25 + h10 * 0.75),
    packOut(acc0.y, acc1.y, acc2.y, h01 * 0.25 + h11 * 0.75),
  );
  outBuf[row1] = vec2<u32>(
    packOut(acc0.z, acc1.z, acc2.z, h10 * 0.75 + h20 * 0.25),
    packOut(acc0.w, acc1.w, acc2.w, h11 * 0.75 + h21 * 0.25),
  );`;
    }
    return `
  let sr0 = ${lyExpr} * ${srcTileW}u + ${lxExpr};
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

  let ox4 = u.dstX + ${oxExpr};
  let oy = (u.dstY + ${oyExpr}) * 4u;
  let outW4 = u.outW >> 2u;
  let row0 = oy * outW4 + ox4;
  let row1 = row0 + outW4;
  let row2 = row1 + outW4;
  let row3 = row2 + outW4;

  outBuf[row0] = vec4<u32>(
    packOut(acc0.x, acc4.x, acc8.x, h00 * 0.375 + h10 * 0.625),
    packOut(acc0.y, acc4.y, acc8.y, h01 * 0.375 + h11 * 0.625),
    packOut(acc0.z, acc4.z, acc8.z, h02 * 0.375 + h12 * 0.625),
    packOut(acc0.w, acc4.w, acc8.w, h03 * 0.375 + h13 * 0.625),
  );
  outBuf[row1] = vec4<u32>(
    packOut(acc1.x, acc5.x, acc9.x, h00 * 0.125 + h10 * 0.875),
    packOut(acc1.y, acc5.y, acc9.y, h01 * 0.125 + h11 * 0.875),
    packOut(acc1.z, acc5.z, acc9.z, h02 * 0.125 + h12 * 0.875),
    packOut(acc1.w, acc5.w, acc9.w, h03 * 0.125 + h13 * 0.875),
  );
  outBuf[row2] = vec4<u32>(
    packOut(acc2.x, acc6.x, acc10.x, h10 * 0.875 + h20 * 0.125),
    packOut(acc2.y, acc6.y, acc10.y, h11 * 0.875 + h21 * 0.125),
    packOut(acc2.z, acc6.z, acc10.z, h12 * 0.875 + h22 * 0.125),
    packOut(acc2.w, acc6.w, acc10.w, h13 * 0.875 + h23 * 0.125),
  );
  outBuf[row3] = vec4<u32>(
    packOut(acc3.x, acc7.x, acc11.x, h10 * 0.625 + h20 * 0.375),
    packOut(acc3.y, acc7.y, acc11.y, h11 * 0.625 + h21 * 0.375),
    packOut(acc3.z, acc7.z, acc11.z, h12 * 0.625 + h22 * 0.375),
    packOut(acc3.w, acc7.w, acc11.w, h13 * 0.625 + h23 * 0.375),
  );`;
  }
  if (scale === 2) {
    const w75 = catmullRomWeightsExact(0.75);
    const w25 = catmullRomWeightsExact(0.25);
    const f = (v) => v.toFixed(8);
    const hRows = [];
    for (let r = 0; r < 5; r++) {
      hRows.push(`  let sr${r} = (${lyExpr} + ${r}u) * ${srcTileW}u + ${lxExpr};`);
      hRows.push(
        `  let h${r}_0 = srcTile[sr${r}] * ${f(w75[0])} + srcTile[sr${r} + 1u] * ${f(w75[1])} + srcTile[sr${r} + 2u] * ${f(w75[2])} + srcTile[sr${r} + 3u] * ${f(w75[3])};`,
      );
      hRows.push(
        `  let h${r}_1 = srcTile[sr${r} + 1u] * ${f(w25[0])} + srcTile[sr${r} + 2u] * ${f(w25[1])} + srcTile[sr${r} + 3u] * ${f(w25[2])} + srcTile[sr${r} + 4u] * ${f(w25[3])};`,
      );
    }
    return `
${hRows.join("\n")}
  let ox2 = u.dstX + ${oxExpr};
  let oy = (u.dstY + ${oyExpr}) * 2u;
  let outW2 = u.outW >> 1u;
  let row0 = oy * outW2 + ox2;
  let row1 = row0 + outW2;
  outBuf[row0] = vec2<u32>(
    packOut(acc0.x, acc1.x, acc2.x, h0_0 * ${f(w75[0])} + h1_0 * ${f(w75[1])} + h2_0 * ${f(w75[2])} + h3_0 * ${f(w75[3])}),
    packOut(acc0.y, acc1.y, acc2.y, h0_1 * ${f(w75[0])} + h1_1 * ${f(w75[1])} + h2_1 * ${f(w75[2])} + h3_1 * ${f(w75[3])}),
  );
  outBuf[row1] = vec2<u32>(
    packOut(acc0.z, acc1.z, acc2.z, h1_0 * ${f(w25[0])} + h2_0 * ${f(w25[1])} + h3_0 * ${f(w25[2])} + h4_0 * ${f(w25[3])}),
    packOut(acc0.w, acc1.w, acc2.w, h1_1 * ${f(w25[0])} + h2_1 * ${f(w25[1])} + h3_1 * ${f(w25[2])} + h4_1 * ${f(w25[3])}),
  );`;
  }
  const phases = [
    { w: catmullRomWeightsExact(0.625), shift: 0 },
    { w: catmullRomWeightsExact(0.875), shift: 0 },
    { w: catmullRomWeightsExact(0.125), shift: 1 },
    { w: catmullRomWeightsExact(0.375), shift: 1 },
  ];
  const f = (v) => v.toFixed(8);
  const lines = [];
  for (let r = 0; r < 5; r++) {
    lines.push(`  let sr${r} = (${lyExpr} + ${r}u) * ${srcTileW}u + ${lxExpr};`);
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
  lines.push(`  let ox4 = u.dstX + ${oxExpr};`);
  lines.push(`  let oy = (u.dstY + ${oyExpr}) * 4u;`);
  lines.push(`  let outW4 = u.outW >> 2u;`);
  lines.push(`  let row0 = oy * outW4 + ox4;`);
  lines.push(`  let row1 = row0 + outW4;`);
  lines.push(`  let row2 = row1 + outW4;`);
  lines.push(`  let row3 = row2 + outW4;`);
  const comps = ["x", "y", "z", "w"];
  for (let dy = 0; dy < 4; dy++) {
    const { w, shift } = phases[dy];
    const items = [];
    for (let dx = 0; dx < 4; dx++) {
      const c = comps[dx];
      const bExpr = `h${shift}_${dx} * ${f(w[0])} + h${shift + 1}_${dx} * ${f(w[1])} + h${shift + 2}_${dx} * ${f(w[2])} + h${shift + 3}_${dx} * ${f(w[3])}`;
      items.push(`    packOut(acc${dy}.${c}, acc${4 + dy}.${c}, acc${8 + dy}.${c}, ${bExpr})`);
    }
    lines.push(`  outBuf[row${dy}] = vec4<u32>(\n${items.join(",\n")},\n  );`);
  }
  return "\n" + lines.join("\n");
}

/**
 * Fused Wave64-Uniform Single-Pass Winograd F(2x2, 3x3) final PixelShuffle + RGB skip shader.
 * Accelerates wide features_d2s layers (C4F32 2x/4x, R6F48 2x) by 2.25x fewer MACs while
 * fusing RGB skip interpolation and pack4x8unorm directly into Phase 3.
 */
export function buildFinalD2SWinogradF23Shader({
  cInV4,
  scale = 2,
  inputSkip = true,
  skipMode = "bilinear",
  fuseSkip = false,
  useF16 = false,
  useSubgroups = false,
  maxWorkgroupStorageBytes = 16384,
}) {
  const t = types(useF16);
  const cOutV4 = scale === 2 ? 3 : 12;
  const vec4Bytes = useF16 ? 8 : 16;
  const srcPad = skipMode === "catmull_rom" ? 2 : 1;
  const srcTileW = 16 + srcPad * 2;
  const srcTileH = 16 + srcPad * 2;
  const srcTileArea = srcTileW * srcTileH;
  const srcTileBytes = srcTileArea * 16;
  const availLdsBytes = maxWorkgroupStorageBytes - srcTileBytes;
  const zBlk = Math.min(cInV4, availLdsBytes >= 4 * 324 * vec4Bytes ? 4 : availLdsBytes >= 2 * 324 * vec4Bytes ? 2 : 1);
  // In f32 scale=4 (cOutV4=12), process 4 output vec4s per channel pass (R, G, B) to avoid VGPR spilling.
  const passPBlk = !useF16 && cOutV4 === 12 ? 4 : cOutV4;
  const numPasses = cOutV4 / passPBlk;
  const p3Batch = useF16 && passPBlk % 2 === 0 && availLdsBytes >= 2048 * vec4Bytes ? 2 : 1;
  const ldsElems = Math.max(zBlk * 324, p3Batch * 1024);

  const enableHeader = `${t.enable}${useSubgroups ? "enable subgroups;\n" : ""}`;
  const entryParams = useSubgroups
    ? `  @builtin(subgroup_id) sgId: u32,
  @builtin(subgroup_size) sgSize: u32,
  @builtin(subgroup_invocation_id) sgLane: u32,
  @builtin(workgroup_id) wid: vec3<u32>,`
    : `  @builtin(local_invocation_index) lidx: u32,
  @builtin(workgroup_id) wid: vec3<u32>,`;
  const threadIndexSetup = useSubgroups
    ? `  let sgBase = sgId * sgSize;
  let lidx = sgBase + sgLane;
  let wave = subgroupBroadcastFirst(sgBase >> 6u);
  let lane = lidx & 63u;`
    : `  let wave = lidx >> 6u;
  let lane = lidx & 63u;`;
  const skipExpr = inputSkip ? " + baseRgba.rgb" : "";
  const cast3 = useF16
    ? "vec3<f32>(f32(rVal), f32(gVal), f32(bVal))"
    : "vec3<f32>(rVal, gVal, bVal)";
  const skipBufBinding = fuseSkip ? `@group(0) @binding(5) var<storage, read> skipBuf: array<${t.V4}>;\n` : "";
  const tileLoadExpr = (pixExpr, zExpr) =>
    fuseSkip
      ? `mixBuf[(${zExpr}) * planeStride + ${pixExpr}] + skipBuf[(${zExpr}) * planeStride + ${pixExpr}]`
      : `mixBuf[(${zExpr}) * planeStride + ${pixExpr}]`;

  const zLoadLines = [];
  for (let zi = 0; zi < zBlk; zi++) {
    const zExpr = `z0 + ${zi}u`;
    const body = `      lds[${zi * 324}u + lidx] = select(${t.zeroV4}, ${tileLoadExpr("gPix0", zExpr)}, inB0);
      if (hasPix1) { lds[${zi * 324 + 256}u + lidx] = select(${t.zeroV4}, ${tileLoadExpr("gPix1", zExpr)}, inB1); }`;
    if (cInV4 % zBlk === 0) {
      zLoadLines.push(body);
    } else {
      zLoadLines.push(`      if (${zi}u < zCount) {\n${body}\n      }`);
    }
  }

  const accOutDecls = [];
  for (let p = 0; p < cOutV4; p++) {
    accOutDecls.push(`  var acc${p} = ${t.zeroV4};`);
  }

  const passBlocks = [];
  for (let passIdx = 0; passIdx < numPasses; passIdx++) {
    const pStart = passIdx * passPBlk;
    const mDecls = [];
    for (let pi = 0; pi < passPBlk; pi++) {
      mDecls.push(
        `    var m0_${pi} = ${t.zeroV4}; var m1_${pi} = ${t.zeroV4}; var m2_${pi} = ${t.zeroV4}; var m3_${pi} = ${t.zeroV4};`,
      );
    }
    const zWeightStrideV4 = 4 * passPBlk * 4;
    const waveGroupStrideV4 = cInV4 * zWeightStrideV4;
    const macLines = [];
    for (let fk = 0; fk < 4; fk++) {
      for (let pi = 0; pi < passPBlk; pi++) {
        const off = (fk * passPBlk + pi) * 4;
        macLines.push(
          `          m${fk}_${pi} += ${t.M4}(params[wZ + ${off}u], params[wZ + ${off + 1}u], params[wZ + ${off + 2}u], params[wZ + ${off + 3}u]) * v${fk};`,
        );
      }
    }

    const p3Blocks = [];
    for (let pb = 0; pb < passPBlk; pb += p3Batch) {
      const storeLds = [];
      const extractAcc = [];
      for (let bi = 0; bi < p3Batch; bi++) {
        const pi = pb + bi;
        const pGlobal = pStart + pi;
        const bOff = bi * 1024;
        storeLds.push(
          `      lds[${bOff}u + (f0 + 0u) * 64u + lane] = m0_${pi};`,
          `      lds[${bOff}u + (f0 + 1u) * 64u + lane] = m1_${pi};`,
          `      lds[${bOff}u + (f0 + 2u) * 64u + lane] = m2_${pi};`,
          `      lds[${bOff}u + (f0 + 3u) * 64u + lane] = m3_${pi};`,
        );
        extractAcc.push(`        {
          let bOff = ${bOff}u + p3Tile;
          var val: ${t.V4};
          if (p3SubY == 0u) {
            let sEnd = lds[bOff + (0u + p3CEnd) * 64u] + lds[bOff + (4u + p3CEnd) * 64u] + lds[bOff + (8u + p3CEnd) * 64u];
            let s1 = lds[bOff + 1u * 64u] + lds[bOff + 5u * 64u] + lds[bOff + 9u * 64u];
            let s2 = lds[bOff + 2u * 64u] + lds[bOff + 6u * 64u] + lds[bOff + 10u * 64u];
            val = select(sEnd + s1 + s2, s1 - s2 - sEnd, p3SubX == 1u) + params[${pGlobal}u];
          } else {
            let sEnd = lds[bOff + (4u + p3CEnd) * 64u] - lds[bOff + (8u + p3CEnd) * 64u] - lds[bOff + (12u + p3CEnd) * 64u];
            let s1 = lds[bOff + 5u * 64u] - lds[bOff + 9u * 64u] - lds[bOff + 13u * 64u];
            let s2 = lds[bOff + 6u * 64u] - lds[bOff + 10u * 64u] - lds[bOff + 14u * 64u];
            val = select(sEnd + s1 + s2, s1 - s2 - sEnd, p3SubX == 1u) + params[${pGlobal}u];
          }
          acc${pGlobal} = val;
        }`);
      }
      const needTrail = pb + p3Batch < passPBlk || passIdx + 1 < numPasses;
      p3Blocks.push(`    {
${storeLds.join("\n")}
      workgroupBarrier();
      if (p3InAct) {
${extractAcc.join("\n")}
      }${needTrail ? "\n      workgroupBarrier();" : ""}
    }`);
    }

    passBlocks.push(`  {
${mDecls.join("\n")}
    let wWaveBase = ${cOutV4}u + (wave * ${numPasses}u + ${passIdx}u) * ${waveGroupStrideV4}u;
    for (var z0 = 0u; z0 < C_IN_V4; z0 += Z_BLK) {
      let zCount = min(Z_BLK, C_IN_V4 - z0);
${zLoadLines.join("\n")}
      workgroupBarrier();
      if (inAct) {
        for (var zi = 0u; zi < zCount; zi++) {
          let zTile = zi * 324u;
          let a0 = lds[zTile + rA];      let a1 = lds[zTile + rA + 1u];
          let a2 = lds[zTile + rA + 2u]; let a3 = lds[zTile + rA + 3u];
          let b0 = lds[zTile + rB];      let b1 = lds[zTile + rB + 1u];
          let b2 = lds[zTile + rB + 2u]; let b3 = lds[zTile + rB + 3u];
          let t0 = select(a0 - b0, a0 + b0, isAdd);
          let t1 = select(a1 - b1, a1 + b1, isAdd);
          let t2 = select(a2 - b2, a2 + b2, isAdd);
          let t3 = select(a3 - b3, a3 + b3, isAdd);
          let v0 = t0 - t2;
          let v1 = t1 + t2;
          let v2 = t2 - t1;
          let v3 = t1 - t3;
          let wZ = wWaveBase + (z0 + zi) * ${zWeightStrideV4}u;
${macLines.join("\n")}
        }
      }
      workgroupBarrier();
    }
${p3Blocks.join("\n")}
  }`);
  }

  const skipAndWriteBody = buildD2SSkipAndWriteBody({
    scale,
    skipMode,
    srcTileW,
    lxExpr: "p3OxL",
    lyExpr: "p3OyL",
    oxExpr: "u32(p3Ox)",
    oyExpr: "u32(p3Oy)",
  });

  return /* wgsl */ `${enableHeader}
${TILE_PARAMS_STRUCT}

const C_IN_V4: u32 = ${cInV4}u;
const Z_BLK: u32 = ${zBlk}u;
const SRC_TILE_W: u32 = ${srcTileW}u;
const SRC_TILE_H: u32 = ${srcTileH}u;
const SRC_TILE_AREA: u32 = ${srcTileArea}u;

@group(0) @binding(0) var<uniform> u: TileParams;
@group(0) @binding(1) var<storage, read> mixBuf: array<${t.V4}>;
@group(0) @binding(2) var<storage, read> params: array<${t.V4}>;
@group(0) @binding(3) var<storage, read> srcBuf: array<u32>;
@group(0) @binding(4) var<storage, read_write> outBuf: array<${scale === 2 ? "vec2<u32>" : "vec4<u32>"}>;
${skipBufBinding}
var<workgroup> lds: array<${t.V4}, ${ldsElems}>;
var<workgroup> srcTile: array<vec4<f32>, ${srcTileArea}>;

fn packOut(rVal: ${t.F}, gVal: ${t.F}, bVal: ${t.F}, baseRgba: vec4<f32>) -> u32 {
  let resRgb = ${cast3};
  let rgbOut = clamp(resRgb${skipExpr}, vec3<f32>(0.0), vec3<f32>(1.0));
  let aOut = clamp(baseRgba.a, 0.0, 1.0);
  return pack4x8unorm(vec4<f32>(rgbOut, aOut));
}

@compute @workgroup_size(256, 1, 1)
fn main(
${entryParams}
) {
${threadIndexSetup}
  let f0 = wave * 4u;

  let parX = i32((u.srcX + u.actX) & 1u);
  let parY = i32((u.srcY + u.actY) & 1u);
  let baseX = i32(u.actX + wid.x * 16u) - 1 - parX;
  let baseY = i32(u.actY + wid.y * 16u) - 1 - parY;
  let w = i32(u.tileW);
  let h = i32(u.tileH);
  let planeStride = u.tileW * u.tileH;

  let py0 = lidx / 18u;
  let px0 = lidx - py0 * 18u;
  let sx0 = baseX + i32(px0);
  let sy0 = baseY + i32(py0);
  let inB0 = (sx0 >= 0 && sx0 < w && sy0 >= 0 && sy0 < h);
  let gPix0 = select(0u, u32(sy0) * u.tileW + u32(sx0), inB0);

  let hasPix1 = lidx < 68u;
  let pix1 = lidx + 256u;
  let py1 = pix1 / 18u;
  let px1 = pix1 - py1 * 18u;
  let sx1 = baseX + i32(px1);
  let sy1 = baseY + i32(py1);
  let inB1 = hasPix1 && (sx1 >= 0 && sx1 < w && sy1 >= 0 && sy1 < h);
  let gPix1 = select(0u, u32(sy1) * u.tileW + u32(sx1), inB1);

  let tx = lane & 7u;
  let ty = lane >> 3u;
  let gx0 = i32(wid.x * 16u + tx * 2u) - parX;
  let gy0 = i32(wid.y * 16u + ty * 2u) - parY;
  let inAct = (gx0 + 1 >= 0 && gx0 < i32(u.actW) && gy0 + 1 >= 0 && gy0 < i32(u.actH));

  let rOff0 = (ty * 2u) * 18u + tx * 2u;
  let rA = select(select(rOff0 + 18u, rOff0 + 36u, wave == 2u), rOff0, wave == 0u);
  let rB = select(select(rOff0 + 36u, rOff0 + 18u, wave == 2u), rOff0 + 54u, wave == 3u);
  let isAdd = (wave == 1u);

  let p3SubY = wave >> 1u;
  let p3Ty = (wave & 1u) * 4u + (lane >> 4u);
  let p3OxL = lane & 15u;
  let p3OyL = p3Ty * 2u + p3SubY;
  let p3SubX = p3OxL & 1u;
  let p3CEnd = select(0u, 3u, p3SubX == 1u);
  let p3Tile = p3Ty * 8u + (p3OxL >> 1u);
  let p3Ox = i32(wid.x * 16u + p3OxL) - parX;
  let p3Oy = i32(wid.y * 16u + p3OyL) - parY;
  let p3InAct = (p3Ox >= 0 && p3Ox < i32(u.actW) && p3Oy >= 0 && p3Oy < i32(u.actH));

${accOutDecls.join("\n")}

${passBlocks.join("\n")}

  let sBaseX = i32(u.actX + wid.x * 16u) - ${srcPad} - parX;
  let sBaseY = i32(u.actY + wid.y * 16u) - ${srcPad} - parY;
  let maxX = w - 1;
  let maxY = h - 1;
  for (var idx = lidx; idx < SRC_TILE_AREA; idx += 256u) {
    let sy = clamp(sBaseY + i32(idx / SRC_TILE_W), 0, maxY);
    let sx = clamp(sBaseX + i32(idx - (idx / SRC_TILE_W) * SRC_TILE_W), 0, maxX);
    srcTile[idx] = unpack4x8unorm(srcBuf[(u.srcY + u32(sy)) * u.fullW + (u.srcX + u32(sx))]);
  }
  workgroupBarrier();

  if (!p3InAct) {
    return;
  }

${skipAndWriteBody}
}
`;
}

/**
 * Lightweight GPU-only copy from a tightly packed linear rgba8unorm u32 buffer into a 2D texture.
 * Allows renderToCanvas to present upscaled frames without a GPU -> CPU -> GPU round-trip.
 */
export function buildBufferToTextureShader() {
  return /* wgsl */ `
struct CopyDims {
  width: u32,
  height: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> dims: CopyDims;
@group(0) @binding(1) var<storage, read> srcBuf: array<u32>;
@group(0) @binding(2) var dstTex: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= dims.width || gid.y >= dims.height) {
    return;
  }
  let px = unpack4x8unorm(srcBuf[gid.y * dims.width + gid.x]);
  textureStore(dstTex, vec2<i32>(i32(gid.x), i32(gid.y)), px);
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
