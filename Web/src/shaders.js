// SPDX-FileCopyrightText: 2026 perennialtech contributors
// SPDX-License-Identifier: MIT

/**
 * WGSL compute and render shader builders for clean-still RGB ArtCNN models (C-series & R-series).
 *
 * All intermediate feature maps use planar vec4<F> storage buffers indexed as:
 *   ((z * tileH + y) * tileW + x)
 * Source and output RGBA images use tightly packed linear u32 (rgba8unorm) storage buffers
 * decoded/encoded with unpack4x8unorm / pack4x8unorm for zero-crop single-upload and
 * direct valid-region tile stitching without intermediate textures or row-padding copies.
 *
 * When `useF16` is true (adapters with `shader-f16`), weights, workgroup tiles,
 * and intermediate feature buffers use `f16` / `vec4<f16>` / `mat4x4<f16>`.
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

function activationExpr(varName, activation, leakySlope, t, preluOffsetExpr = null) {
  if (activation === "relu") {
    return `max(${varName}, ${t.zeroV4})`;
  }
  if (activation === "leaky_relu") {
    return `max(${varName}, ${varName} * ${t.lit(leakySlope)})`;
  }
  if (activation === "prelu" && preluOffsetExpr) {
    return `max(${varName}, ${varName} * params[${preluOffsetExpr}])`;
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
 * First 3x3 convolution: packed RGBA8 linear u32 buffer -> C_OUT_V4 planar vec4<F> buffer.
 */
export function buildConvIn3Shader({ cOutV4, activation = "none", leakySlope = 0.1, preluSlopes = null, useF16 = false }) {
  const t = types(useF16);
  const hasPrelu = activation === "prelu" && Boolean(preluSlopes);
  const preluOff = cOutV4 * 28;
  const act = activationExpr("acc", activation, leakySlope, t, hasPrelu ? `${preluOff}u + p` : null);
  const rgbExpr = useF16
    ? "vec4<f16>(vec3<f16>(unpack4x8unorm(srcBuf[(u.srcY + u32(sy)) * u.fullW + (u.srcX + u32(sx))]).rgb), 0.0h)"
    : "vec4<f32>(unpack4x8unorm(srcBuf[(u.srcY + u32(sy)) * u.fullW + (u.srcX + u32(sx))]).rgb, 0.0)";
  return /* wgsl */ `${t.enable}
${TILE_PARAMS_STRUCT}

const C_OUT_V4: u32 = ${cOutV4}u;
const TILE_W: u32 = ${TILE_W}u;
const TILE_H: u32 = ${TILE_H}u;
const TILE_AREA: u32 = ${TILE_AREA}u;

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

  let ox = u.actX + gid.x;
  let oy = u.actY + gid.y;
  let planeStride = u.tileW * u.tileH;
  let outPix = oy * u.tileW + ox;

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
  const hasPrelu = activation === "prelu" && Boolean(preluSlopes);
  const preluOff = cOutV4 + cOutV4 * cInV4 * 36;
  const act = activationExpr("acc", activation, leakySlope, t, hasPrelu ? `${preluOff}u + p` : null);
  const sharedElems = TILE_AREA * cInV4;
  const resBinding = residualAdd
    ? `@group(0) @binding(4) var<storage, read> resBuf: array<${t.V4}>;\n`
    : "";
  const resAddStmt = residualAdd ? `    acc += resBuf[p * planeStride + outPix];\n` : "";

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
 *   1. Loads input features (optionally adding conv0 skipBuf if `fuseSkip` is true) into shared memory
 *   2. Runs F -> 12 (2x: 3 vec4s) or F -> 48 (4x: 12 vec4s) 3x3 conv on ONLY valid tile pixels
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
  const sharedElems = TILE_AREA * cInV4;
  const skipExpr = inputSkip ? " + baseRgba.rgb" : "";
  const cast3 = useF16
    ? "vec3<f32>(f32(rVal), f32(gVal), f32(bVal))"
    : "vec3<f32>(rVal, gVal, bVal)";

  const srcPad = skipMode === "catmull_rom" ? 2 : 1;
  const srcTileW = WG_X + srcPad * 2;
  const srcTileH = WG_Y + srcPad * 2;
  const srcTileArea = srcTileW * srcTileH;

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

  let convBody;
  if (scale === 2) {
    convBody = `  var acc0 = params[0];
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
        acc0 += ${t.M4}(params[b0 + kOff], params[b0 + kOff + 1u], params[b0 + kOff + 2u], params[b0 + kOff + 3u]) * v;
        acc1 += ${t.M4}(params[b1 + kOff], params[b1 + kOff + 1u], params[b1 + kOff + 2u], params[b1 + kOff + 3u]) * v;
        acc2 += ${t.M4}(params[b2 + kOff], params[b2 + kOff + 1u], params[b2 + kOff + 2u], params[b2 + kOff + 3u]) * v;
      }
    }
  }`;
  } else {
    const accDecls = [];
    const baseDecls = [];
    const macStmts = [];
    for (let p = 0; p < 12; p++) {
      accDecls.push(`  var acc${p} = params[${p}];`);
      baseDecls.push(`  let b${p} = 12u + strideP * ${p}u;`);
      macStmts.push(
        `        acc${p} += ${t.M4}(params[b${p} + kOff], params[b${p} + kOff + 1u], params[b${p} + kOff + 2u], params[b${p} + kOff + 3u]) * v;`,
      );
    }
    convBody = `${accDecls.join("\n")}
  let strideP = C_IN_V4 * 36u;
${baseDecls.join("\n")}

  for (var z = 0u; z < C_IN_V4; z++) {
    let zTile = z * TILE_AREA;
    let zOff = z * 36u;
    for (var ky = 0u; ky < 3u; ky++) {
      let rowBase = zTile + (lid.y + ky) * TILE_W + lid.x;
      for (var kx = 0u; kx < 3u; kx++) {
        let v = tile[rowBase + kx];
        let kOff = zOff + (ky * 3u + kx) * 4u;
${macStmts.join("\n")}
      }
    }
  }`;
  }

  return /* wgsl */ `${t.enable}
${TILE_PARAMS_STRUCT}

const C_IN_V4: u32 = ${cInV4}u;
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

  for (var ty = lid.y; ty < TILE_H; ty += ${WG_Y}u) {
    let sy = baseY + i32(ty);
    for (var tx = lid.x; tx < TILE_W; tx += ${WG_X}u) {
      let sx = baseX + i32(tx);
      let inBounds = (sx >= 0 && sx < w && sy >= 0 && sy < h);
      let pix = select(0u, u32(sy) * u.tileW + u32(sx), inBounds);
      let tOff = ty * TILE_W + tx;
      for (var z = 0u; z < C_IN_V4; z++) {
        let idx = z * planeStride + pix;
        tile[z * TILE_AREA + tOff] = select(${t.zeroV4}, ${tileLoadExpr}, inBounds);
      }
    }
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

  if (gid.x >= u.actW || gid.y >= u.actH) {
    return;
  }

${convBody}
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
