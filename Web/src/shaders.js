// SPDX-FileCopyrightText: 2026 perennialtech contributors
// SPDX-License-Identifier: MIT

/**
 * WGSL compute and render shader builders for clean-still RGB ArtCNN models (C-series & R-series).
 *
 * Intermediate feature maps use planar vec4<F> storage buffers indexed as:
 *   ((z * tileH + y) * tileW + x)
 * Source and output RGBA images use tightly packed linear u32 (rgba8unorm) storage buffers
 * decoded/encoded with unpack4x8unorm / pack4x8unorm.
 *
 * Wide 3x3 convolutions (cInV4 >= 4, cOutV4 >= 4, cOutV4 % 4 === 0) and wide 2x features_d2s
 * layers use fused single-pass wave-uniform Winograd F(2x2, 3x3) (2.25x fewer MACs, zero
 * intermediate transform buffers). Lightweight layers use coalesced 8x8 direct kernels.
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
        V4: "vec4<f16>",
        M4: "mat4x4<f16>",
        zeroV4: "vec4<f16>(0.0h)",
        lit: (v) => `${Number(v).toFixed(6)}h`,
      }
    : {
        enable: "",
        F: "f32",
        V4: "vec4<f32>",
        M4: "mat4x4<f32>",
        zeroV4: "vec4<f32>(0.0)",
        lit: (v) => `${Number(v).toFixed(6)}`,
      };
}

function activationExpr(varName, activation, leakySlope, t, slopeExpr = null) {
  if (activation === "relu") return `max(${varName}, ${t.zeroV4})`;
  if (activation === "leaky_relu") return `max(${varName}, ${varName} * ${t.lit(leakySlope)})`;
  if (activation === "prelu" && slopeExpr) return `max(${varName}, ${varName} * ${slopeExpr})`;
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

function packOutFn(t, useF16, inputSkip) {
  const cast3 = useF16 ? "vec3<f32>(f32(rVal), f32(gVal), f32(bVal))" : "vec3<f32>(rVal, gVal, bVal)";
  const skipExpr = inputSkip ? " + baseRgba.rgb" : "";
  return `fn packOut(rVal: ${t.F}, gVal: ${t.F}, bVal: ${t.F}, baseRgba: vec4<f32>) -> u32 {
  let rgbOut = clamp(${cast3}${skipExpr}, vec3<f32>(0.0), vec3<f32>(1.0));
  return pack4x8unorm(vec4<f32>(rgbOut, clamp(baseRgba.a, 0.0, 1.0)));
}`;
}

/**
 * Separable 2-tap (bilinear) or 4-tap (Catmull-Rom) RGB skip + vectorized coalesced output stores.
 * outW and ox are guaranteed multiples of scale (2 -> vec2<u32>, 4 -> vec4<u32>).
 */
function buildD2SSkipAndWriteBody({ scale, skipMode, srcTileW, lxExpr, lyExpr, oxExpr, oyExpr }) {
  const f = (v) => v.toFixed(8);
  const comps = ["x", "y", "z", "w"];
  const isBilinear = skipMode === "bilinear";
  const phases = isBilinear
    ? scale === 2
      ? [
          { w: [0.25, 0.75], shift: 0 },
          { w: [0.75, 0.25], shift: 1 },
        ]
      : [
          { w: [0.375, 0.625], shift: 0 },
          { w: [0.125, 0.875], shift: 0 },
          { w: [0.875, 0.125], shift: 1 },
          { w: [0.625, 0.375], shift: 1 },
        ]
    : scale === 2
      ? [
          { w: catmullRomWeightsExact(0.75), shift: 0 },
          { w: catmullRomWeightsExact(0.25), shift: 1 },
        ]
      : [
          { w: catmullRomWeightsExact(0.625), shift: 0 },
          { w: catmullRomWeightsExact(0.875), shift: 0 },
          { w: catmullRomWeightsExact(0.125), shift: 1 },
          { w: catmullRomWeightsExact(0.375), shift: 1 },
        ];

  const taps = phases[0].w.length;
  const numRows = taps + 1;
  const lines = [];

  for (let r = 0; r < numRows; r++) {
    lines.push(`  let sr${r} = (${lyExpr} + ${r}u) * ${srcTileW}u + ${lxExpr};`);
    for (let dx = 0; dx < scale; dx++) {
      const { w, shift } = phases[dx];
      const terms = w.map((weight, k) => `srcTile[sr${r} + ${shift + k}u] * ${f(weight)}`).join(" + ");
      lines.push(`  let h${r}_${dx} = ${terms};`);
    }
  }

  const shiftW = scale === 2 ? 1 : 2;
  const vecType = scale === 2 ? "vec2<u32>" : "vec4<u32>";
  lines.push(`  let outWVec = u.outW >> ${shiftW}u;`);
  lines.push(`  let rowBase = (u.dstY + ${oyExpr}) * ${scale}u * outWVec + (u.dstX + ${oxExpr});`);

  for (let dy = 0; dy < scale; dy++) {
    const { w, shift } = phases[dy];
    const items = [];
    for (let dx = 0; dx < scale; dx++) {
      const bExpr = w.map((weight, k) => `h${shift + k}_${dx} * ${f(weight)}`).join(" + ");
      const [rA, gA, bA] =
        scale === 2
          ? [`acc0.${comps[dy * 2 + dx]}`, `acc1.${comps[dy * 2 + dx]}`, `acc2.${comps[dy * 2 + dx]}`]
          : [`acc${dy}.${comps[dx]}`, `acc${4 + dy}.${comps[dx]}`, `acc${8 + dy}.${comps[dx]}`];
      items.push(`    packOut(${rA}, ${gA}, ${bA}, ${bExpr})`);
    }
    lines.push(`  outBuf[rowBase + ${dy}u * outWVec] = ${vecType}(\n${items.join(",\n")},\n  );`);
  }
  return "\n" + lines.join("\n");
}

export function useWinogradF23({ cInV4, cOutV4 }) {
  return cInV4 >= 4 && cOutV4 >= 4 && cOutV4 % 4 === 0;
}

export function denseDispatchConfig({ cInV4, cOutV4, useF16 }) {
  if (useWinogradF23({ cInV4, cOutV4 })) {
    const pBlk = useF16 ? (cOutV4 <= 12 ? cOutV4 : cOutV4 % 6 === 0 ? 6 : 4) : 4;
    return { outTileX: 16, outTileY: 16, pBlk, gz: cOutV4 / pBlk, winograd: true };
  }
  return { outTileX: WG_X, outTileY: WG_Y, gz: 1, winograd: false };
}

export function useWinogradD2S({ cInV4, scale = 2, skipMode = "bilinear", useF16 = false, maxWorkgroupStorageBytes = 16384 }) {
  if (cInV4 < 4 || scale !== 2) return false;
  const vec4Bytes = useF16 ? 8 : 16;
  const srcPad = skipMode === "catmull_rom" ? 2 : 1;
  const srcTileBytes = (16 + srcPad * 2) * (16 + srcPad * 2) * 16;
  return 1024 * vec4Bytes + srcTileBytes <= maxWorkgroupStorageBytes;
}

export function d2sDispatchConfig({ cInV4 = 0, scale = 2, skipMode = "bilinear", useF16 = false, maxWorkgroupStorageBytes = 16384 } = {}) {
  if (useWinogradD2S({ cInV4, scale, skipMode, useF16, maxWorkgroupStorageBytes })) {
    return { outTileX: 16, outTileY: 16, gz: 1, winograd: true };
  }
  return { outTileX: WG_X, outTileY: WG_Y, gz: 1, winograd: false };
}

/**
 * Shared wave-uniform single-pass Winograd F(2x2, 3x3) kernel builder used by both
 * dense 3x3 layers and fused 2x features_d2s layers.
 *
 * Uses 1D @workgroup_size(256, 1, 1) with WGSL-spec subgroup_id * subgroup_size + subgroup_invocation_id
 * indexing (bijection on 0..255 for all power-of-2 subgroup sizes <= 64) so `wave` (0..3) and all
 * weight addresses stay subgroup-uniform for scalar-broadcast loads across GPU architectures.
 *
 * Weight buffer layout (`params`, array<vec4<F>>):
 *   [0 .. C_OUT_V4): biases
 *   [C_OUT_V4 .. C_OUT_V4 + 16 * C_IN_V4 * C_OUT_V4 * 4): U[wave][pGroup][z][fk][pi][col0..3]
 *   [PRELU_OFF .. PRELU_OFF + C_OUT_V4): optional PReLU slopes
 */
function buildWinogradF23Kernel({
  cInV4,
  cOutV4,
  pBlk,
  gz,
  useF16,
  useSubgroups,
  maxWorkgroupStorageBytes,
  isD2S,
  activation = "none",
  leakySlope = 0.1,
  preluSlopes = null,
  residualAdd = false,
  inputSkip = true,
  skipMode = "bilinear",
  fuseSkip = false,
}) {
  const t = types(useF16);
  const vec4Bytes = useF16 ? 8 : 16;
  const srcPad = skipMode === "catmull_rom" ? 2 : 1;
  const srcTileW = 16 + srcPad * 2;
  const srcTileArea = srcTileW * srcTileW;
  const availLdsBytes = maxWorkgroupStorageBytes - (isD2S ? srcTileArea * 16 : 0);
  const zBlk = Math.min(cInV4, availLdsBytes >= 4 * 324 * vec4Bytes ? 4 : availLdsBytes >= 2 * 324 * vec4Bytes ? 2 : 1);
  // Batch 2 output channels per Phase-3 barrier in f16 (16 KB LDS); keep b=1 in f32 to preserve 3 WGs/CU occupancy.
  const p3Batch = useF16 && pBlk % 2 === 0 && availLdsBytes >= 2048 * vec4Bytes ? 2 : 1;
  const ldsElems = Math.max(zBlk * 324, p3Batch * 1024);

  const hasPrelu = !isD2S && activation === "prelu" && Boolean(preluSlopes);
  const preluOff = cOutV4 + 16 * cInV4 * cOutV4 * 4;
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

  const accDecls = [];
  for (let pi = 0; pi < pBlk; pi++) {
    accDecls.push(`  var m0_${pi} = ${t.zeroV4}; var m1_${pi} = ${t.zeroV4}; var m2_${pi} = ${t.zeroV4}; var m3_${pi} = ${t.zeroV4};`);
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
      const emitStore = isD2S
        ? `        acc${pi} = val;`
        : `        let pPlane = pIdx * planeStride;\n${slopeLoad}${resAdd}        outBuf[pPlane + gPix] = ${act};`;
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
${emitStore}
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

  const bindings = isD2S
    ? `@group(0) @binding(0) var<uniform> u: TileParams;
@group(0) @binding(1) var<storage, read> inp: array<${t.V4}>;
@group(0) @binding(2) var<storage, read> params: array<${t.V4}>;
@group(0) @binding(3) var<storage, read> srcBuf: array<u32>;
@group(0) @binding(4) var<storage, read_write> outBuf: array<vec2<u32>>;
${fuseSkip ? `@group(0) @binding(5) var<storage, read> skipBuf: array<${t.V4}>;\n` : ""}
var<workgroup> lds: array<${t.V4}, ${ldsElems}>;
var<workgroup> srcTile: array<vec4<f32>, ${srcTileArea}>;

${packOutFn(t, useF16, inputSkip)}`
    : `@group(0) @binding(0) var<uniform> u: TileParams;
@group(0) @binding(1) var<storage, read> inp: array<${t.V4}>;
@group(0) @binding(2) var<storage, read> params: array<${t.V4}>;
@group(0) @binding(3) var<storage, read_write> outBuf: array<${t.V4}>;
${residualAdd ? `@group(0) @binding(4) var<storage, read> resBuf: array<${t.V4}>;\n` : ""}
var<workgroup> lds: array<${t.V4}, ${ldsElems}>;`;

  const inpLoadExpr = isD2S && fuseSkip ? "inp[inIdx] + skipBuf[inIdx]" : "inp[inIdx]";
  const d2sAccDecls = isD2S ? `  var acc0 = ${t.zeroV4}; var acc1 = ${t.zeroV4}; var acc2 = ${t.zeroV4};\n` : "";
  const d2sEpilogue = isD2S
    ? `
  let sBaseX = i32(u.actX + wid.x * 16u) - ${srcPad} - parX;
  let sBaseY = i32(u.actY + wid.y * 16u) - ${srcPad} - parY;
  let maxX = w - 1;
  let maxY = h - 1;
  for (var idx = lidx; idx < ${srcTileArea}u; idx += 256u) {
    let sy = clamp(sBaseY + i32(idx / ${srcTileW}u), 0, maxY);
    let sx = clamp(sBaseX + i32(idx - (idx / ${srcTileW}u) * ${srcTileW}u), 0, maxX);
    srcTile[idx] = unpack4x8unorm(srcBuf[(u.srcY + u32(sy)) * u.fullW + (u.srcX + u32(sx))]);
  }
  workgroupBarrier();
  if (!p3InAct) { return; }
${buildD2SSkipAndWriteBody({ scale: 2, skipMode, srcTileW, lxExpr: "p3OxL", lyExpr: "p3OyL", oxExpr: "u32(p3Ox)", oyExpr: "u32(p3Oy)" })}`
    : "";

  return /* wgsl */ `${enableHeader}
${TILE_PARAMS_STRUCT}

const C_IN_V4: u32 = ${cInV4}u;
const C_OUT_V4: u32 = ${cOutV4}u;
const Z_BLK: u32 = ${zBlk}u;

${bindings}

@compute @workgroup_size(256, 1, 1)
fn main(
${entryParams}
) {
${threadIndexSetup}
  let f0 = wave * 4u;
  let pBase = ${isD2S ? "0u" : `wid.z * ${pBlk}u`};

  let parX = i32((u.srcX + u.actX) & 1u);
  let parY = i32((u.srcY + u.actY) & 1u);
  let baseX = i32(u.actX + wid.x * 16u) - 1 - parX;
  let baseY = i32(u.actY + wid.y * 16u) - 1 - parY;
  let w = i32(u.tileW);
  let h = i32(u.tileH);
  let planeStride = u.tileW * u.tileH;

  let tx = lane & 7u;
  let ty = lane >> 3u;
  let gx0 = i32(wid.x * 16u + tx * 2u) - parX;
  let gy0 = i32(wid.y * 16u + ty * 2u) - parY;
  let inAct = (gx0 + 1 >= 0 && gx0 < i32(u.actW) && gy0 + 1 >= 0 && gy0 < i32(u.actH));

  let rOff0 = (ty * 2u) * 18u + tx * 2u;
  let rA = select(select(rOff0 + 18u, rOff0 + 36u, wave == 2u), rOff0, wave == 0u);
  let rB = select(select(rOff0 + 36u, rOff0 + 18u, wave == 2u), rOff0 + 54u, wave == 3u);
  let isAdd = (wave == 1u);

${accDecls.join("\n")}

  let wWaveBase = C_OUT_V4 + (wave * ${gz}u + ${isD2S ? "0u" : "wid.z"}) * ${waveGroupStrideV4}u;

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
      let inIdx = (z0 + zi) * planeStride + select(0u, u32(sy) * u.tileW + u32(sx), inBounds);
      lds[idx] = select(${t.zeroV4}, ${inpLoadExpr}, inBounds);
    }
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
${isD2S ? "" : "  let gPix = select(0u, (u.actY + u32(p3Oy)) * u.tileW + (u.actX + u32(p3Ox)), p3InAct);\n"}${d2sAccDecls}
${phase3Blocks.join("\n")}${d2sEpilogue}
}
`;
}

export function buildConvWinogradF23Shader(opts) {
  const { pBlk, gz } = denseDispatchConfig(opts);
  return buildWinogradF23Kernel({
    ...opts,
    pBlk,
    gz,
    useF16: opts.useF16 ?? false,
    useSubgroups: opts.useSubgroups ?? false,
    maxWorkgroupStorageBytes: opts.maxWorkgroupStorageBytes ?? 16384,
    isD2S: false,
  });
}

export function buildFinalD2SWinogradF23Shader(opts) {
  return buildWinogradF23Kernel({
    ...opts,
    cOutV4: 3,
    pBlk: 3,
    gz: 1,
    useF16: opts.useF16 ?? false,
    useSubgroups: opts.useSubgroups ?? false,
    maxWorkgroupStorageBytes: opts.maxWorkgroupStorageBytes ?? 16384,
    isD2S: true,
  });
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
    ? "vec4<f16>(vec3<f16>(unpack4x8unorm(srcBuf[srcIdx]).rgb), 0.0h)"
    : "vec4<f32>(unpack4x8unorm(srcBuf[srcIdx]).rgb, 0.0)";

  const macLines = [];
  for (let ky = 0; ky < 3; ky++) {
    for (let kx = 0; kx < 3; kx++) {
      const k = (ky * 3 + kx) * 3;
      macLines.push(`    acc += params[wBase + ${k}u] * d${ky}_${kx}.x + params[wBase + ${k + 1}u] * d${ky}_${kx}.y + params[wBase + ${k + 2}u] * d${ky}_${kx}.z;`);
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
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let baseX = i32(u.actX + wid.x * ${WG_X}u) - 1;
  let baseY = i32(u.actY + wid.y * ${WG_Y}u) - 1;
  let w = i32(u.tileW);
  let h = i32(u.tileH);

  for (var ty = lid.y; ty < TILE_H; ty += ${WG_Y}u) {
    let sy = baseY + i32(ty);
    for (var tx = lid.x; tx < TILE_W; tx += ${WG_X}u) {
      let sx = baseX + i32(tx);
      let inBounds = (sx >= 0 && sx < w && sy >= 0 && sy < h);
      let srcIdx = select(0u, (u.srcY + u32(sy)) * u.fullW + (u.srcX + u32(sx)), inBounds);
      tile[ty * TILE_W + tx] = select(${t.zeroV4}, ${rgbExpr}, inBounds);
    }
  }
  workgroupBarrier();
  if (gid.x >= u.actW || gid.y >= u.actH) { return; }

  let r0 = lid.y * TILE_W + lid.x;
  let r1 = r0 + TILE_W;
  let r2 = r1 + TILE_W;
  let d0_0 = tile[r0]; let d0_1 = tile[r0 + 1u]; let d0_2 = tile[r0 + 2u];
  let d1_0 = tile[r1]; let d1_1 = tile[r1 + 1u]; let d1_2 = tile[r1 + 2u];
  let d2_0 = tile[r2]; let d2_1 = tile[r2 + 1u]; let d2_2 = tile[r2 + 2u];

  let planeStride = u.tileW * u.tileH;
  let outPix = (u.actY + gid.y) * u.tileW + (u.actX + gid.x);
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
 * Direct coalesced 3x3 convolution for lightweight layers (e.g. C3F8: C=8).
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
  const resBinding = residualAdd ? `@group(0) @binding(4) var<storage, read> resBuf: array<${t.V4}>;\n` : "";

  let computeBody;
  if (cOutV4 <= 4) {
    const accDecls = [];
    const storeLines = [];
    for (let p = 0; p < cOutV4; p++) {
      accDecls.push(`  var acc${p} = params[${p}];`);
      const act = activationExpr(`acc${p}`, activation, leakySlope, t, hasPrelu ? `params[${preluOff + p}u]` : null);
      if (residualAdd) storeLines.push(`  acc${p} += resBuf[${p}u * planeStride + outPix];`);
      storeLines.push(`  outBuf[${p}u * planeStride + outPix] = ${act};`);
    }
    const macLines = [];
    for (let ky = 0; ky < 3; ky++) {
      for (let kx = 0; kx < 3; kx++) {
        const kOff = (ky * 3 + kx) * 4;
        macLines.push(`    { let v = tile[zTile + (lid.y + ${ky}u) * TILE_W + lid.x + ${kx}u];`);
        for (let p = 0; p < cOutV4; p++) {
          const pOff = cOutV4 + p * cInV4 * 36;
          macLines.push(`      let m${p} = ${pOff}u + zOff + ${kOff}u; acc${p} += ${t.M4}(params[m${p}], params[m${p} + 1u], params[m${p} + 2u], params[m${p} + 3u]) * v;`);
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
          let mOff = zBase + (ky * 3u + kx) * 4u;
          acc += ${t.M4}(params[mOff], params[mOff + 1u], params[mOff + 2u], params[mOff + 3u]) * tile[rowBase + kx];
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
var<workgroup> tile: array<${t.V4}, ${TILE_AREA * cInV4}>;

@compute @workgroup_size(${WG_X}, ${WG_Y})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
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
  if (gid.x >= u.actW || gid.y >= u.actH) { return; }

  let outPix = (u.actY + gid.y) * u.tileW + (u.actX + gid.x);
${computeBody}
}
`;
}

/**
 * Direct coalesced final pass for RGB 2x or 4x PixelShuffle + separable RGB skip.
 */
export function buildFinalD2SRgbOutShader({
  cInV4,
  scale = 2,
  inputSkip = true,
  skipMode = "bilinear",
  fuseSkip = false,
  useF16 = false,
}) {
  if (scale !== 2 && scale !== 4) throw new Error(`Unsupported scale: ${scale}. Expected 2 or 4.`);
  if (skipMode !== "bilinear" && skipMode !== "catmull_rom") {
    throw new Error(`Unsupported skipMode: ${skipMode}. Expected "bilinear" or "catmull_rom".`);
  }
  const t = types(useF16);
  const srcPad = skipMode === "catmull_rom" ? 2 : 1;
  const srcTileW = WG_X + srcPad * 2;
  const srcTileArea = srcTileW * srcTileW;
  const vec4Bytes = useF16 ? 8 : 16;
  const zBlk = Math.min(cInV4, Math.max(1, Math.floor((16384 - srcTileArea * 16) / (TILE_AREA * vec4Bytes))));
  const outV4 = scale === 2 ? 3 : 12;

  const accDecls = [];
  const baseDecls = [];
  const macStmts = [];
  for (let p = 0; p < outV4; p++) {
    accDecls.push(`  var acc${p} = params[${p}];`);
    baseDecls.push(`  let b${p} = ${outV4}u + strideP * ${p}u;`);
    macStmts.push(`          acc${p} += ${t.M4}(params[b${p} + kOff], params[b${p} + kOff + 1u], params[b${p} + kOff + 2u], params[b${p} + kOff + 3u]) * v;`);
  }
  const unrolled = [];
  for (let ky = 0; ky < 3; ky++) {
    for (let kx = 0; kx < 3; kx++) {
      unrolled.push(`        { let v = tile[r${ky} + ${kx}u]; let kOff = zOff + ${(ky * 3 + kx) * 4}u;\n${macStmts.join("\n")}\n        }`);
    }
  }

  return /* wgsl */ `${t.enable}
${TILE_PARAMS_STRUCT}

const C_IN_V4: u32 = ${cInV4}u;
const Z_BLK: u32 = ${zBlk}u;
const TILE_W: u32 = ${TILE_W}u;
const TILE_H: u32 = ${TILE_H}u;
const TILE_AREA: u32 = ${TILE_AREA}u;
const SRC_TILE_W: u32 = ${srcTileW}u;

@group(0) @binding(0) var<uniform> u: TileParams;
@group(0) @binding(1) var<storage, read> mixBuf: array<${t.V4}>;
@group(0) @binding(2) var<storage, read> params: array<${t.V4}>;
@group(0) @binding(3) var<storage, read> srcBuf: array<u32>;
@group(0) @binding(4) var<storage, read_write> outBuf: array<${scale === 2 ? "vec2<u32>" : "vec4<u32>"}>;
${fuseSkip ? `@group(0) @binding(5) var<storage, read> skipBuf: array<${t.V4}>;\n` : ""}
var<workgroup> tile: array<${t.V4}, ${TILE_AREA * zBlk}>;
var<workgroup> srcTile: array<vec4<f32>, ${srcTileArea}>;

${packOutFn(t, useF16, inputSkip)}

@compute @workgroup_size(${WG_X}, ${WG_Y})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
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
          tile[zi * TILE_AREA + tOff] = select(${t.zeroV4}, ${fuseSkip ? "mixBuf[idx] + skipBuf[idx]" : "mixBuf[idx]"}, inBounds);
        }
      }
    }
    workgroupBarrier();

    if (inAct) {
      for (var zi = 0u; zi < zCount; zi++) {
        let zOff = (z0 + zi) * 36u;
        let r0 = zi * TILE_AREA + lid.y * TILE_W + lid.x;
        let r1 = r0 + TILE_W;
        let r2 = r1 + TILE_W;
${unrolled.join("\n")}
      }
    }
    workgroupBarrier();
  }

  let sBaseX = i32(u.actX + wid.x * ${WG_X}u) - ${srcPad};
  let sBaseY = i32(u.actY + wid.y * ${WG_Y}u) - ${srcPad};
  let maxX = w - 1;
  let maxY = h - 1;
  for (var ty = lid.y; ty < SRC_TILE_W; ty += ${WG_Y}u) {
    let sy = clamp(sBaseY + i32(ty), 0, maxY);
    for (var tx = lid.x; tx < SRC_TILE_W; tx += ${WG_X}u) {
      let sx = clamp(sBaseX + i32(tx), 0, maxX);
      srcTile[ty * SRC_TILE_W + tx] = unpack4x8unorm(srcBuf[(u.srcY + u32(sy)) * u.fullW + (u.srcX + u32(sx))]);
    }
  }
  workgroupBarrier();
  if (!inAct) { return; }
${buildD2SSkipAndWriteBody({ scale, skipMode, srcTileW, lxExpr: "lid.x", lyExpr: "lid.y", oxExpr: "gid.x", oyExpr: "gid.y" })}
}
`;
}

/**
 * Lightweight GPU-only copy from a tightly packed linear rgba8unorm u32 buffer into a 2D texture.
 */
export function buildBufferToTextureShader() {
  return /* wgsl */ `
struct CopyDims { width: u32, height: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<uniform> dims: CopyDims;
@group(0) @binding(1) var<storage, read> srcBuf: array<u32>;
@group(0) @binding(2) var dstTex: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= dims.width || gid.y >= dims.height) { return; }
  textureStore(dstTex, vec2<i32>(i32(gid.x), i32(gid.y)), unpack4x8unorm(srcBuf[gid.y * dims.width + gid.x]));
}
`;
}

/**
 * Fullscreen render shader displaying ArtCNN output or a live split comparison vs. bilinear source.
 */
export function buildPresentShader() {
  return /* wgsl */ `
struct PresentParams { split: f32, showLine: f32, _pad0: f32, _pad1: f32 };
struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vsMain(@builtin(vertex_index) idx: u32) -> VSOut {
  var positions = array<vec2<f32>, 3>(vec2<f32>(-1.0, -3.0), vec2<f32>(3.0, 1.0), vec2<f32>(-1.0, 1.0));
  let p = positions[idx];
  return VSOut(vec4<f32>(p, 0.0, 1.0), vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5));
}

@group(0) @binding(0) var<uniform> params: PresentParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var upTex: texture_2d<f32>;
@group(0) @binding(3) var linSampler: sampler;

@fragment
fn fsMain(in: VSOut) -> @location(0) vec4<f32> {
  return select(textureSample(upTex, linSampler, in.uv), textureSample(srcTex, linSampler, in.uv), in.uv.x < params.split);
}
`;
}
