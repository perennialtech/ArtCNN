// SPDX-FileCopyrightText: 2026 perennialtech contributors
// SPDX-License-Identifier: MIT

/**
 * Overlap-tiled WebGL 2 ArtCNN clean-still RGB upscaler (2x and native/chained 4x).
 * Uses GLSL ES 3.00 Multiple Render Targets (MRT), std140 UBO weights with unrolled
 * channel loops, 1-pixel zero-padded TEXTURE_2D_ARRAY feature planes (RGBA16F with
 * RGBA32F fallback), shrinking active halos, 2-step low-res MRT + high-res PixelShuffle/skip
 * output, strip-pipelined PBO readback, and zero-readback GPU canvas presentation.
 */

import { float16ToFloat32 } from "./color.js";
import { planTiles } from "./tiling.js";

const FULLSCREEN_VERT = `#version 300 es
precision highp float;
void main() {
  vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

function sourceToImageData(source) {
  if (source instanceof ImageData) return source;
  const width = source.naturalWidth > 0 ? source.naturalWidth : source.width;
  const height = source.naturalWidth > 0 ? source.naturalHeight : source.height;
  if (!(width > 0 && height > 0)) throw new Error("Unsupported image source: missing dimensions.");
  const canvas = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(width, height) : document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(source, 0, 0, width, height);
  return ctx.getImageData(0, 0, width, height);
}

function glslActivation(v, activation, leakySlope, slopeExpr) {
  if (activation === "relu") return `max(${v}, vec4(0.0))`;
  if (activation === "leaky_relu") return `max(${v}, ${v} * ${Number(leakySlope).toFixed(6)})`;
  if (activation === "prelu" && slopeExpr) return `max(${v}, ${v} * ${slopeExpr})`;
  return v;
}

export function buildWebGLConvIn3Frag({ pCount, activation = "none", leakySlope = 0.1, hasPrelu = false }) {
  const outs = Array.from({ length: pCount }, (_, i) => `layout(location = ${i}) out vec4 out${i};`).join("\n");
  const slopeField = hasPrelu ? `  vec4 uSlope[${pCount}];\n` : "";
  const accDecls = Array.from({ length: pCount }, (_, i) => `  vec4 acc${i} = uBias[${i}];`).join("\n");
  const macLines = [];
  for (let ky = -1; ky <= 1; ky++) {
    for (let kx = -1; kx <= 1; kx++) {
      const k = ((ky + 1) * 3 + (kx + 1)) * 3;
      macLines.push(`  { vec3 rgb = fetchSrc(pos + ivec2(${kx}, ${ky}));`);
      for (let i = 0; i < pCount; i++) {
        const wb = i * 27 + k;
        macLines.push(`    acc${i} += uW[${wb}] * rgb.r + uW[${wb + 1}] * rgb.g + uW[${wb + 2}] * rgb.b;`);
      }
      macLines.push(`  }`);
    }
  }
  const writeLines = Array.from({ length: pCount }, (_, i) => {
    const slope = hasPrelu ? `uSlope[${i}]` : null;
    return `  out${i} = ${glslActivation(`acc${i}`, activation, leakySlope, slope)};`;
  }).join("\n");

  return `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uSrcTex;
layout(std140) uniform WBlock {
  vec4 uBias[${pCount}];
${slopeField}  vec4 uW[${pCount * 27}];
};
uniform ivec2 uTileSize;
uniform ivec2 uSrcOffset;

${outs}

vec3 fetchSrc(ivec2 p) {
  if (p.x < 0 || p.y < 0 || p.x >= uTileSize.x || p.y >= uTileSize.y) return vec3(0.0);
  return texelFetch(uSrcTex, uSrcOffset + p, 0).rgb;
}

void main() {
  ivec2 pos = ivec2(gl_FragCoord.xy) - 1;
${accDecls}
${macLines.join("\n")}
${writeLines}
}
`;
}

export function buildWebGLConvDenseFrag({
  cInV4,
  pCount,
  activation = "none",
  leakySlope = 0.1,
  hasPrelu = false,
  residualAdd = false,
  fuseInputSkip = false,
}) {
  const outs = Array.from({ length: pCount }, (_, i) => `layout(location = ${i}) out vec4 out${i};`).join("\n");
  const slopeField = hasPrelu ? `  vec4 uSlope[${pCount}];\n` : "";
  const accDecls = Array.from({ length: pCount }, (_, i) => `  vec4 acc${i} = uBias[${i}];`).join("\n");
  const fetchExpr = (kx, ky, z) =>
    fuseInputSkip
      ? `(texelFetch(uInTex, ivec3(pos + ivec2(${kx}, ${ky}), ${z}), 0) + texelFetch(uSkipTex, ivec3(pos + ivec2(${kx}, ${ky}), ${z}), 0))`
      : `texelFetch(uInTex, ivec3(pos + ivec2(${kx}, ${ky}), ${z}), 0)`;

  const macLines = [];
  for (let z = 0; z < cInV4; z++) {
    for (let ky = -1; ky <= 1; ky++) {
      for (let kx = -1; kx <= 1; kx++) {
        const base = (z * 9 + (ky + 1) * 3 + (kx + 1)) * pCount;
        const ms = Array.from({ length: pCount }, (_, i) => `acc${i} += uW[${base + i}] * v;`).join(" ");
        macLines.push(`  { vec4 v = ${fetchExpr(kx, ky, z)}; ${ms} }`);
      }
    }
  }

  const writeLines = Array.from({ length: pCount }, (_, i) => {
    const resLine = residualAdd ? `  acc${i} += texelFetch(uResTex, ivec3(pos, uPStart + ${i}), 0);\n` : "";
    const slope = hasPrelu ? `uSlope[${i}]` : null;
    return `${resLine}  out${i} = ${glslActivation(`acc${i}`, activation, leakySlope, slope)};`;
  }).join("\n");

  const resUniform = residualAdd ? "uniform highp sampler2DArray uResTex;\nuniform int uPStart;\n" : "";
  const skipUniform = fuseInputSkip ? "uniform highp sampler2DArray uSkipTex;\n" : "";

  return `#version 300 es
precision highp float;
precision highp int;

uniform highp sampler2DArray uInTex;
${resUniform}${skipUniform}layout(std140) uniform WBlock {
  vec4 uBias[${pCount}];
${slopeField}  mat4 uW[${cInV4 * 9 * pCount}];
};

${outs}

void main() {
  ivec2 pos = ivec2(gl_FragCoord.xy);
${accDecls}
${macLines.join("\n")}
${writeLines}
}
`;
}

export function buildWebGLD2SShuffleFrag({ scale = 2, inputSkip = true, skipMode = "bilinear" }) {
  if (scale !== 2 && scale !== 4) throw new Error(`Unsupported scale: ${scale}. Expected 2 or 4.`);
  if (skipMode !== "bilinear" && skipMode !== "catmull_rom") {
    throw new Error(`Unsupported skipMode: ${skipMode}. Expected "bilinear" or "catmull_rom".`);
  }

  const pickRgb =
    scale === 2
      ? `  int subIdx = subY * 2 + subX;
  vec4 r4 = texelFetch(uD2STex, ivec3(inPos, 0), 0);
  vec4 g4 = texelFetch(uD2STex, ivec3(inPos, 1), 0);
  vec4 b4 = texelFetch(uD2STex, ivec3(inPos, 2), 0);
  vec3 res = vec3(r4[subIdx], g4[subIdx], b4[subIdx]);`
      : `  vec4 r4 = texelFetch(uD2STex, ivec3(inPos, subY), 0);
  vec4 g4 = texelFetch(uD2STex, ivec3(inPos, 4 + subY), 0);
  vec4 b4 = texelFetch(uD2STex, ivec3(inPos, 8 + subY), 0);
  vec3 res = vec3(r4[subX], g4[subX], b4[subX]);`;

  const skipHelpers =
    skipMode === "catmull_rom"
      ? `vec4 catmullRomW(float t) {
  float t2 = t * t;
  float t3 = t2 * t;
  return vec4(
    -0.5 * t3 + t2 - 0.5 * t,
     1.5 * t3 - 2.5 * t2 + 1.0,
    -1.5 * t3 + 2.0 * t2 + 0.5 * t,
     0.5 * t3 - 0.5 * t2
  );
}

vec4 sampleSkip(ivec2 outPos) {
  vec2 uv = (vec2(outPos) + 0.5) / float(${scale}) - 0.5;
  ivec2 base = ivec2(floor(uv));
  vec4 wx = catmullRomW(uv.x - float(base.x));
  vec4 wy = catmullRomW(uv.y - float(base.y));
  ivec2 maxC = uSrcSize - 1;
  vec4 acc = vec4(0.0);
  for (int j = 0; j < 4; j++) {
    int sy = clamp(base.y + j - 1, 0, maxC.y);
    vec4 row =
      texelFetch(uSrcTex, ivec2(clamp(base.x - 1, 0, maxC.x), sy), 0) * wx.x +
      texelFetch(uSrcTex, ivec2(clamp(base.x,     0, maxC.x), sy), 0) * wx.y +
      texelFetch(uSrcTex, ivec2(clamp(base.x + 1, 0, maxC.x), sy), 0) * wx.z +
      texelFetch(uSrcTex, ivec2(clamp(base.x + 2, 0, maxC.x), sy), 0) * wx.w;
    acc += row * wy[j];
  }
  return acc;
}`
      : `vec4 sampleSkip(ivec2 outPos) {
  vec2 s = clamp((vec2(outPos) + 0.5) / float(${scale}) - 0.5, vec2(0.0), vec2(uSrcSize - 1));
  ivec2 p0 = ivec2(floor(s));
  ivec2 p1 = min(p0 + 1, uSrcSize - 1);
  vec2 f = s - vec2(p0);
  vec4 v00 = texelFetch(uSrcTex, p0, 0);
  vec4 v10 = texelFetch(uSrcTex, ivec2(p1.x, p0.y), 0);
  vec4 v01 = texelFetch(uSrcTex, ivec2(p0.x, p1.y), 0);
  vec4 v11 = texelFetch(uSrcTex, p1, 0);
  return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}`;

  const rgbExpr = inputSkip ? "res + baseRgba.rgb" : "res";

  return `#version 300 es
precision highp float;
precision highp int;

uniform highp sampler2DArray uD2STex;
uniform sampler2D uSrcTex;
uniform ivec2 uValidOffset;
uniform ivec2 uDstOffset;
uniform ivec2 uSrcSize;

out vec4 fragColor;

${skipHelpers}

void main() {
  ivec2 outPos = ivec2(gl_FragCoord.xy);
  ivec2 localOut = outPos - uDstOffset * ${scale};
  ivec2 inPos = uValidOffset + 1 + localOut / ${scale};
  int subX = localOut.x % ${scale};
  int subY = localOut.y % ${scale};
${pickRgb}
  vec4 baseRgba = sampleSkip(outPos);
  vec4 outRgba = vec4(clamp(${rgbExpr}, 0.0, 1.0), clamp(baseRgba.a, 0.0, 1.0));
  fragColor = floor(outRgba * 255.0 + 0.5) / 255.0;
}
`;
}

export function buildWebGLPresentFrag() {
  return `#version 300 es
precision highp float;

uniform sampler2D uSrcTex;
uniform sampler2D uUpTex;
uniform float uSplit;
uniform vec2 uCanvasSize;

out vec4 fragColor;

void main() {
  vec2 uv = vec2(gl_FragCoord.x / uCanvasSize.x, 1.0 - gl_FragCoord.y / uCanvasSize.y);
  fragColor = uv.x < uSplit ? texture(uSrcTex, uv) : texture(uUpTex, uv);
}
`;
}

function compileProgram(gl, vertSrc, fragSrc) {
  const compile = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error(`WebGL2 shader compile failed: ${log}`);
    }
    return sh;
  };
  const vs = compile(gl.VERTEX_SHADER, vertSrc);
  const fs = compile(gl.FRAGMENT_SHADER, fragSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`WebGL2 program link failed: ${log}`);
  }
  return prog;
}

function createIn3Ubo(gl, src, slopes, cOutV4, pStart, pCount) {
  const biasFloats = cOutV4 * 4;
  const headerFloats = pCount * 4 * (slopes ? 2 : 1);
  const data = new Float32Array(headerFloats + pCount * 108);
  data.set(src.subarray(pStart * 4, (pStart + pCount) * 4), 0);
  if (slopes) data.set(slopes.slice(pStart * 4, (pStart + pCount) * 4), pCount * 4);
  for (let i = 0; i < pCount; i++) {
    const srcOff = biasFloats + (pStart + i) * 108;
    data.set(src.subarray(srcOff, srcOff + 108), headerFloats + i * 108);
  }
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.UNIFORM_BUFFER, buf);
  gl.bufferData(gl.UNIFORM_BUFFER, data, gl.STATIC_DRAW);
  return buf;
}

function createDenseUbo(gl, src, slopes, cInV4, cOutV4, pStart, pCount) {
  const biasFloats = cOutV4 * 4;
  const headerFloats = pCount * 4 * (slopes ? 2 : 1);
  const data = new Float32Array(headerFloats + cInV4 * 9 * pCount * 16);
  data.set(src.subarray(pStart * 4, (pStart + pCount) * 4), 0);
  if (slopes) data.set(slopes.slice(pStart * 4, (pStart + pCount) * 4), pCount * 4);
  for (let z = 0; z < cInV4; z++) {
    for (let k = 0; k < 9; k++) {
      for (let i = 0; i < pCount; i++) {
        const srcOff = biasFloats + ((pStart + i) * cInV4 + z) * 144 + k * 16;
        const dstOff = headerFloats + ((z * 9 + k) * pCount + i) * 16;
        data.set(src.subarray(srcOff, srcOff + 16), dstOff);
      }
    }
  }
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.UNIFORM_BUFFER, buf);
  gl.bufferData(gl.UNIFORM_BUFFER, data, gl.STATIC_DRAW);
  return buf;
}

function createRgba8Tex(gl, width, height, linear = false) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  const filter = linear ? gl.LINEAR : gl.NEAREST;
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, width, height);
  return tex;
}

function createFeatureArrayTex(gl, internalFormat, width, height, layers) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, internalFormat, width, height, layers);
  return tex;
}

function cropRgba(rgba, width, sx, sy, sw, sh) {
  const out = new Uint8Array(sw * sh * 4);
  for (let y = 0; y < sh; y++) {
    const srcOff = ((sy + y) * width + sx) * 4;
    out.set(rgba.subarray(srcOff, srcOff + sw * 4), y * sw * 4);
  }
  return out;
}

let _webgl2SupportCache = null;

export function isWebGL2Available() {
  return typeof WebGL2RenderingContext !== "undefined";
}

export function detectWebGL2Support(options = {}) {
  if (!options.forceRefresh && _webgl2SupportCache) return _webgl2SupportCache;
  try {
    const canvas =
      typeof OffscreenCanvas !== "undefined"
        ? new OffscreenCanvas(1, 1)
        : typeof document !== "undefined"
          ? document.createElement("canvas")
          : null;
    if (!canvas) {
      _webgl2SupportCache = { available: false, f16: false, f32: false, maxDrawBuffers: 0 };
      return _webgl2SupportCache;
    }
    const gl = canvas.getContext("webgl2", {
      antialias: false,
      depth: false,
      stencil: false,
      alpha: false,
      powerPreference: options.powerPreference || "high-performance",
    });
    if (!gl) {
      _webgl2SupportCache = { available: false, f16: false, f32: false, maxDrawBuffers: 0 };
      return _webgl2SupportCache;
    }
    const extFloat = Boolean(gl.getExtension("EXT_color_buffer_float"));
    const extHalf = extFloat || Boolean(gl.getExtension("EXT_color_buffer_half_float"));
    const maxDrawBuffers = gl.getParameter(gl.MAX_DRAW_BUFFERS) || 4;
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    _webgl2SupportCache = { available: extFloat || extHalf, f16: extHalf, f32: extFloat, maxDrawBuffers };
    return _webgl2SupportCache;
  } catch {
    _webgl2SupportCache = { available: false, f16: false, f32: false, maxDrawBuffers: 0 };
    return _webgl2SupportCache;
  }
}

export class WebGL2Upscaler {
  constructor(gl, ownsContext, model, compiled, weightUbos, precision, featFormat, maxMrt) {
    this.backend = "webgl2";
    this.precision = precision;
    this.gl = gl;
    this.model = model;
    this._ownsContext = ownsContext;
    this._modelScale = model.manifest.scale || 2;
    this._hasMixGlobal = model.manifest.layers.some((l) => l.role === "mix_global");
    this._featFormat = featFormat;
    this._maxMrt = maxMrt;
    this._compiled = compiled;
    this._weightUbos = weightUbos;

    this._vao = gl.createVertexArray();
    this._scratch = null;
    this._srcTex = null;
    this._srcW = 0;
    this._srcH = 0;
    this._midTex = null;
    this._midFbo = null;
    this._midW = 0;
    this._midH = 0;
    this._outTex = null;
    this._outFbo = null;
    this._outW = 0;
    this._outH = 0;
    this._pbos = [];
    this._pboBytes = 0;
    this._destroyed = false;
    this._queue = Promise.resolve();
  }

  static async create(model, options = {}) {
    let gl = options.gl || null;
    let ownsContext = false;
    if (!gl) {
      const canvas =
        options.canvas ||
        (typeof OffscreenCanvas !== "undefined"
          ? new OffscreenCanvas(1, 1)
          : typeof document !== "undefined"
            ? document.createElement("canvas")
            : null);
      if (!canvas) throw new Error("WebGL 2 is not available in this environment.");
      gl = canvas.getContext("webgl2", {
        antialias: false,
        depth: false,
        stencil: false,
        alpha: false,
        preserveDrawingBuffer: false,
        powerPreference: options.powerPreference || "high-performance",
      });
      if (!gl) throw new Error("Failed to acquire WebGL 2 context.");
      ownsContext = !options.canvas;
    }

    const extFloat = Boolean(gl.getExtension("EXT_color_buffer_float"));
    const extHalf = extFloat || Boolean(gl.getExtension("EXT_color_buffer_half_float"));
    if (!extFloat && !extHalf) {
      if (ownsContext) gl.getExtension("WEBGL_lose_context")?.loseContext();
      throw new Error("WebGL 2 float/half-float color attachments are not supported.");
    }

    const wantF16 = model.precision === "f16";
    const useF16Tex = (wantF16 && extHalf) || !extFloat;
    const featFormat = useF16Tex ? gl.RGBA16F : gl.RGBA32F;
    const precision = useF16Tex ? "f16" : "f32";
    const hwMaxMrt = Math.min(8, Math.max(1, gl.getParameter(gl.MAX_DRAW_BUFFERS) || 4));
    const maxMrt = options.maxDrawBuffers ? Math.min(hwMaxMrt, Math.max(1, options.maxDrawBuffers)) : hwMaxMrt;
    const hwMaxUbo = gl.getParameter(gl.MAX_UNIFORM_BLOCK_SIZE) || 16384;
    const maxUboBytes = options.maxUniformBlockSize ? Math.min(hwMaxUbo, Math.max(16384, options.maxUniformBlockSize)) : hwMaxUbo;

    const { manifest, weights } = model;
    const modelScale = manifest.scale || 2;
    const skipMode = manifest.skip_mode || "bilinear";
    const hasMixGlobal = manifest.layers.some((l) => l.role === "mix_global");
    const rawBytes = new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength);

    const progCache = new Map();
    const getProg = (fragSrc) => {
      let entry = progCache.get(fragSrc);
      if (!entry) {
        const prog = compileProgram(gl, FULLSCREEN_VERT, fragSrc);
        gl.useProgram(prog);
        const wBlockIdx = gl.getUniformBlockIndex(prog, "WBlock");
        if (wBlockIdx !== gl.INVALID_INDEX) gl.uniformBlockBinding(prog, wBlockIdx, 0);
        const loc = (name) => gl.getUniformLocation(prog, name);
        const locs = {
          uSrcTex: loc("uSrcTex"),
          uInTex: loc("uInTex"),
          uResTex: loc("uResTex"),
          uSkipTex: loc("uSkipTex"),
          uD2STex: loc("uD2STex"),
          uUpTex: loc("uUpTex"),
          uTileSize: loc("uTileSize"),
          uSrcOffset: loc("uSrcOffset"),
          uPStart: loc("uPStart"),
          uValidOffset: loc("uValidOffset"),
          uDstOffset: loc("uDstOffset"),
          uSrcSize: loc("uSrcSize"),
          uSplit: loc("uSplit"),
          uCanvasSize: loc("uCanvasSize"),
        };
        if (locs.uSrcTex !== null) gl.uniform1i(locs.uSrcTex, 0);
        if (locs.uInTex !== null) gl.uniform1i(locs.uInTex, 0);
        if (locs.uD2STex !== null) gl.uniform1i(locs.uD2STex, 1);
        if (locs.uUpTex !== null) gl.uniform1i(locs.uUpTex, 1);
        if (locs.uResTex !== null) gl.uniform1i(locs.uResTex, 2);
        if (locs.uSkipTex !== null) gl.uniform1i(locs.uSkipTex, 2);
        entry = { prog, locs };
        progCache.set(fragSrc, entry);
      }
      return entry;
    };

    const weightUbos = [];
    const layerSpecs = [];

    for (const layer of manifest.layers) {
      const offset = wantF16 ? layer.byte_offset_f16 : layer.byte_offset;
      const length = wantF16 ? layer.byte_length_f16 : layer.byte_length;
      const slice = rawBytes.subarray(offset, offset + length);
      const src = wantF16
        ? float16ToFloat32(new Uint16Array(slice.buffer, slice.byteOffset, slice.byteLength / 2))
        : new Float32Array(slice.buffer, slice.byteOffset, slice.byteLength / 4);
      const slopes = layer.activation === "prelu" && layer.prelu_slopes ? layer.prelu_slopes : null;

      const cInV4 = layer.c_in / 4;
      const cOutV4 = layer.c_out / 4;
      const bytesPerP = (slopes ? 32 : 16) + (layer.role === "entry" ? 27 * 16 : cInV4 * 9 * 64);
      const maxStep = Math.min(maxMrt, Math.max(1, Math.floor(maxUboBytes / bytesPerP)));
      const numPasses = Math.ceil(cOutV4 / maxStep);
      const balancedStep = Math.ceil(cOutV4 / numPasses);

      const passes = [];
      for (let pStart = 0; pStart < cOutV4; pStart += balancedStep) {
        const pCount = Math.min(balancedStep, cOutV4 - pStart);
        let frag;
        let ubo;
        if (layer.role === "entry") {
          frag = buildWebGLConvIn3Frag({
            pCount,
            activation: layer.activation,
            leakySlope: manifest.leaky_slope,
            hasPrelu: Boolean(slopes),
          });
          ubo = createIn3Ubo(gl, src, slopes, cOutV4, pStart, pCount);
        } else if (layer.role === "features_d2s") {
          frag = buildWebGLConvDenseFrag({
            cInV4,
            pCount,
            activation: "none",
            fuseInputSkip: !hasMixGlobal,
          });
          ubo = createDenseUbo(gl, src, null, cInV4, cOutV4, pStart, pCount);
        } else {
          const residualAdd = Boolean(layer.residual_add) || layer.role === "mix_global";
          frag = buildWebGLConvDenseFrag({
            cInV4,
            pCount,
            activation: layer.activation,
            leakySlope: manifest.leaky_slope,
            hasPrelu: Boolean(slopes),
            residualAdd,
          });
          ubo = createDenseUbo(gl, src, slopes, cInV4, cOutV4, pStart, pCount);
        }
        weightUbos.push(ubo);
        passes.push({ pStart, pCount, ubo, progEntry: getProg(frag) });
      }
      layerSpecs.push({ role: layer.role, passes });
    }

    const d2sShuffle = getProg(buildWebGLD2SShuffleFrag({ scale: modelScale, inputSkip: manifest.input_skip, skipMode }));
    const present = getProg(buildWebGLPresentFrag());
    const programs = Array.from(progCache.values()).map((e) => e.prog);

    return new WebGL2Upscaler(
      gl,
      ownsContext,
      model,
      { layers: layerSpecs, d2sShuffle, present, programs },
      weightUbos,
      precision,
      featFormat,
      maxMrt,
    );
  }

  _enqueue(fn) {
    const next = this._queue.then(fn, fn);
    this._queue = next.catch(() => {});
    return next;
  }

  _clearAllLayers(texKey, tex, numLayers, scissor = null) {
    const gl = this.gl;
    gl.clearColor(0, 0, 0, 0);
    if (scissor) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(scissor[0], scissor[1], scissor[2], scissor[3]);
    } else {
      gl.disable(gl.SCISSOR_TEST);
    }
    for (let p = 0; p < numLayers; p += this._maxMrt) {
      const cnt = Math.min(this._maxMrt, numLayers - p);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._getMrtFbo(texKey, tex, p, cnt));
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    if (scissor) gl.disable(gl.SCISSOR_TEST);
  }

  _ensureScratch(w, h) {
    if (this._scratch && this._scratch.w >= w && this._scratch.h >= h) return this._scratch;
    this._destroyScratch();
    const gl = this.gl;
    const filtersV4 = this.model.manifest.filters / 4;
    const d2sV4 = this._modelScale === 2 ? 3 : 12;
    const pw = w + 2;
    const ph = h + 2;
    this._scratch = {
      w,
      h,
      filtersV4,
      skipTex: createFeatureArrayTex(gl, this._featFormat, pw, ph, filtersV4),
      texA: createFeatureArrayTex(gl, this._featFormat, pw, ph, filtersV4),
      texB: createFeatureArrayTex(gl, this._featFormat, pw, ph, filtersV4),
      texC: createFeatureArrayTex(gl, this._featFormat, pw, ph, filtersV4),
      d2sTex: createFeatureArrayTex(gl, this._featFormat, pw, ph, d2sV4),
      fbos: new Map(),
    };
    // Initialize the 1-pixel zero border around all padded feature arrays once.
    for (const [k, t] of [
      ["skip", this._scratch.skipTex],
      ["A", this._scratch.texA],
      ["B", this._scratch.texB],
      ["C", this._scratch.texC],
    ]) {
      this._clearAllLayers(k, t, filtersV4);
    }
    return this._scratch;
  }

  _clearTileEdgeBorders(tileW, tileH) {
    const s = this._scratch;
    const clearRight = tileW < s.w;
    const clearBottom = tileH < s.h;
    if (!clearRight && !clearBottom) return;
    const targets = [
      ["skip", s.skipTex],
      ["A", s.texA],
      ["B", s.texB],
      ["C", s.texC],
    ];
    for (const [k, t] of targets) {
      if (clearRight) this._clearAllLayers(k, t, s.filtersV4, [tileW + 1, 1, 1, tileH]);
      if (clearBottom) this._clearAllLayers(k, t, s.filtersV4, [1, tileH + 1, tileW + 1, 1]);
    }
  }

  _destroyScratch() {
    if (!this._scratch) return;
    const gl = this.gl;
    for (const fbo of this._scratch.fbos.values()) gl.deleteFramebuffer(fbo);
    for (const k of ["skipTex", "texA", "texB", "texC", "d2sTex"]) gl.deleteTexture(this._scratch[k]);
    this._scratch = null;
  }

  _getMrtFbo(texKey, tex, pStart, pCount) {
    const key = `${texKey}:${pStart}:${pCount}`;
    let fbo = this._scratch.fbos.get(key);
    if (fbo) return fbo;
    const gl = this.gl;
    fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    const drawBufs = [];
    for (let i = 0; i < pCount; i++) {
      const att = gl.COLOR_ATTACHMENT0 + i;
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, att, tex, 0, pStart + i);
      drawBufs.push(att);
    }
    gl.drawBuffers(drawBufs);
    this._scratch.fbos.set(key, fbo);
    return fbo;
  }

  _ensureSrcTex(srcBytes, width, height) {
    const gl = this.gl;
    if (!this._srcTex || this._srcW !== width || this._srcH !== height) {
      if (this._srcTex) gl.deleteTexture(this._srcTex);
      this._srcTex = createRgba8Tex(gl, width, height, true);
      this._srcW = width;
      this._srcH = height;
    }
    gl.bindTexture(gl.TEXTURE_2D, this._srcTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, srcBytes);
    return this._srcTex;
  }

  _ensureOutputTarget(slot, width, height) {
    const gl = this.gl;
    const texK = `_${slot}Tex`;
    const fboK = `_${slot}Fbo`;
    const wK = `_${slot}W`;
    const hK = `_${slot}H`;
    if (!this[texK] || this[wK] !== width || this[hK] !== height) {
      if (this[fboK]) gl.deleteFramebuffer(this[fboK]);
      if (this[texK]) gl.deleteTexture(this[texK]);
      this[texK] = createRgba8Tex(gl, width, height, true);
      this[fboK] = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this[fboK]);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this[texK], 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
      this[wK] = width;
      this[hK] = height;
    }
    return { tex: this[texK], fbo: this[fboK] };
  }

  _ensurePbos(count, bytesEach) {
    if (this._pbos.length >= count && this._pboBytes >= bytesEach) return this._pbos;
    const gl = this.gl;
    for (const b of this._pbos) gl.deleteBuffer(b);
    this._pbos = Array.from({ length: count }, () => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, b);
      gl.bufferData(gl.PIXEL_PACK_BUFFER, bytesEach, gl.STREAM_READ);
      return b;
    });
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    this._pboBytes = bytesEach;
    return this._pbos;
  }

  _runTiles(tiles, srcTex, srcW, srcH, outFbo) {
    const gl = this.gl;
    const layers = this._compiled.layers;
    const numLayers = layers.length;
    const modelScale = this._modelScale;
    const { skipTex, texA, texB, texC, d2sTex } = this._scratch;
    const d2sShuffle = this._compiled.d2sShuffle;

    gl.bindVertexArray(this._vao);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.SCISSOR_TEST);

    for (const t of tiles) {
      this._clearTileEdgeBorders(t.srcW, t.srcH);
      let curTex = skipTex;
      let curKey = "skip";
      let resAnchorTex = skipTex;
      let resAnchorKey = "skip";

      for (let l = 0; l < numLayers; l++) {
        const layer = layers[l];
        const rem = numLayers - 1 - l;
        const actX = Math.max(0, t.validX - rem);
        const actY = Math.max(0, t.validY - rem);
        const actW = Math.min(t.srcW, t.validX + t.validW + rem) - actX;
        const actH = Math.min(t.srcH, t.validY + t.validH + rem) - actY;

        let dstTex;
        let dstKey;
        let resTex = null;
        let skipBind = null;

        if (layer.role === "entry") {
          dstTex = skipTex;
          dstKey = "skip";
        } else if (layer.role === "res_conv1") {
          resAnchorTex = curTex;
          resAnchorKey = curKey;
          dstTex = texC;
          dstKey = "C";
        } else if (layer.role === "res_conv2") {
          dstTex = resAnchorKey === "A" ? texB : texA;
          dstKey = resAnchorKey === "A" ? "B" : "A";
          resTex = resAnchorTex;
        } else if (layer.role === "mix_global") {
          dstTex = curKey === "A" ? texB : texA;
          dstKey = curKey === "A" ? "B" : "A";
          resTex = skipTex;
        } else if (layer.role === "features_d2s") {
          dstTex = d2sTex;
          dstKey = "d2s";
          if (!this._hasMixGlobal) skipBind = skipTex;
        } else {
          dstTex = curKey === "A" ? texB : texA;
          dstKey = curKey === "A" ? "B" : "A";
        }

        if (layer.role === "entry") {
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, srcTex);
        } else {
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D_ARRAY, curTex);
          if (resTex || skipBind) {
            gl.activeTexture(gl.TEXTURE2);
            gl.bindTexture(gl.TEXTURE_2D_ARRAY, resTex || skipBind);
          }
        }

        gl.viewport(actX + 1, actY + 1, actW, actH);
        for (const p of layer.passes) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, this._getMrtFbo(dstKey, dstTex, p.pStart, p.pCount));
          gl.useProgram(p.progEntry.prog);
          gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, p.ubo);
          const locs = p.progEntry.locs;
          if (locs.uTileSize !== null) gl.uniform2i(locs.uTileSize, t.srcW, t.srcH);
          if (locs.uSrcOffset !== null) gl.uniform2i(locs.uSrcOffset, t.srcX, t.srcY);
          if (locs.uPStart !== null) gl.uniform1i(locs.uPStart, p.pStart);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
        }

        if (layer.role !== "features_d2s") {
          curTex = dstTex;
          curKey = dstKey;
        }
      }

      gl.bindFramebuffer(gl.FRAMEBUFFER, outFbo);
      gl.viewport(t.dstX * modelScale, t.dstY * modelScale, t.validW * modelScale, t.validH * modelScale);
      gl.useProgram(d2sShuffle.prog);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, srcTex);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, d2sTex);
      const sl = d2sShuffle.locs;
      gl.uniform2i(sl.uValidOffset, t.validX, t.validY);
      gl.uniform2i(sl.uDstOffset, t.dstX, t.dstY);
      gl.uniform2i(sl.uSrcSize, srcW, srcH);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
  }

  _groupTileStrips(tiles, modelScale, outW) {
    const strips = [];
    let cur = null;
    for (const t of tiles) {
      if (!cur || cur.dstY !== t.dstY) {
        cur = {
          dstY: t.dstY,
          y0: t.dstY * modelScale,
          h: t.validH * modelScale,
          byteOff: t.dstY * modelScale * outW * 4,
          byteLen: t.validH * modelScale * outW * 4,
          tiles: [],
        };
        strips.push(cur);
      }
      cur.tiles.push(t);
    }
    return strips;
  }

  _preparePass(srcBytes, width, height, scale, options) {
    if (this._destroyed) throw new Error("Upscaler has been destroyed.");
    if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
    const modelScale = this._modelScale;
    const chained = modelScale === 2 && scale === 4;
    if (scale !== modelScale && !chained) {
      throw new Error(`Unsupported scale: ${scale} for ${modelScale}x model.`);
    }
    const outW = width * scale;
    const outH = height * scale;
    const maxTex = this.gl.getParameter(this.gl.MAX_TEXTURE_SIZE) || 4096;
    if (
      width > maxTex ||
      height > maxTex ||
      outW > maxTex ||
      outH > maxTex ||
      (chained && (width * 2 > maxTex || height * 2 > maxTex))
    ) {
      return null;
    }
    const tileSize = options.tileSize ?? 512;
    const overlap = options.overlap ?? Math.max(2, this.model.manifest.receptive_radius || 8);
    const tiles1 = planTiles(width, height, tileSize, overlap);
    const tiles2 = chained ? planTiles(width * 2, height * 2, tileSize, overlap) : null;

    let maxW = 0;
    let maxH = 0;
    for (const t of tiles1) {
      if (t.srcW > maxW) maxW = t.srcW;
      if (t.srcH > maxH) maxH = t.srcH;
    }
    if (tiles2) {
      for (const t of tiles2) {
        if (t.srcW > maxW) maxW = t.srcW;
        if (t.srcH > maxH) maxH = t.srcH;
      }
    }

    this._ensureScratch(maxW, maxH);
    const srcTex = this._ensureSrcTex(srcBytes, width, height);
    const outTarget = this._ensureOutputTarget("out", outW, outH);
    const midTarget = chained ? this._ensureOutputTarget("mid", width * 2, height * 2) : null;
    return { chained, tiles1, tiles2, srcTex, midTarget, outTarget, outW, outH };
  }

  async _upscale(srcBytes, width, height, scale, options = {}, progressOffset = 0, progressSpan = 1) {
    const plan = this._preparePass(srcBytes, width, height, scale, options);
    if (!plan) {
      // Fallback for ultra-large images exceeding GL MAX_TEXTURE_SIZE.
      const modelScale = this._modelScale;
      if (modelScale === 2 && scale === 4) {
        const mid = await this._upscale(srcBytes, width, height, 2, options, progressOffset, 0.25 * progressSpan);
        return this._upscale(mid, width * 2, height * 2, 2, options, progressOffset + 0.25 * progressSpan, 0.75 * progressSpan);
      }
      const tileSize = options.tileSize ?? 512;
      const overlap = options.overlap ?? Math.max(2, this.model.manifest.receptive_radius || 8);
      const tiles = planTiles(width, height, tileSize, overlap);
      if (tiles.length === 1) throw new Error("Tile exceeds WebGL 2 MAX_TEXTURE_SIZE.");
      const outW = width * modelScale;
      const out = new Uint8ClampedArray(outW * height * modelScale * 4);
      for (let i = 0; i < tiles.length; i++) {
        if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
        const t = tiles[i];
        const crop = cropRgba(srcBytes, width, t.srcX, t.srcY, t.srcW, t.srcH);
        const tileOut = await this._upscale(crop, t.srcW, t.srcH, modelScale, {
          ...options,
          tileSize: Math.max(t.srcW, t.srcH),
          overlap: 0,
          onProgress: undefined,
        });
        const tOutW = t.srcW * modelScale;
        const rowBytes = t.validW * modelScale * 4;
        for (let y = 0; y < t.validH * modelScale; y++) {
          const srcOff = ((t.validY * modelScale + y) * tOutW + t.validX * modelScale) * 4;
          out.set(tileOut.subarray(srcOff, srcOff + rowBytes), ((t.dstY * modelScale + y) * outW + t.dstX * modelScale) * 4);
        }
        options.onProgress?.(progressOffset + ((i + 1) / tiles.length) * progressSpan);
      }
      return out;
    }

    const { chained, tiles1, tiles2, srcTex, midTarget, outTarget, outW, outH } = plan;
    const gl = this.gl;

    let finalTiles = tiles1;
    let finalSrcTex = srcTex;
    let finalSrcW = width;
    let finalSrcH = height;
    let pOff = progressOffset;
    let pSpan = progressSpan;

    if (chained) {
      this._runTiles(tiles1, srcTex, width, height, midTarget.fbo);
      options.onProgress?.(progressOffset + 0.25 * progressSpan);
      finalTiles = tiles2;
      finalSrcTex = midTarget.tex;
      finalSrcW = width * 2;
      finalSrcH = height * 2;
      pOff = progressOffset + 0.25 * progressSpan;
      pSpan = 0.75 * progressSpan;
    }

    const strips = this._groupTileStrips(finalTiles, this._modelScale, outW);
    const out = new Uint8ClampedArray(outW * outH * 4);

    if (strips.length === 1 && out.byteLength <= 16 * 1024 * 1024) {
      this._runTiles(strips[0].tiles, finalSrcTex, finalSrcW, finalSrcH, outTarget.fbo);
      gl.bindFramebuffer(gl.FRAMEBUFFER, outTarget.fbo);
      gl.pixelStorei(gl.PACK_ALIGNMENT, 4);
      gl.readPixels(0, 0, outW, outH, gl.RGBA, gl.UNSIGNED_BYTE, out);
      options.onProgress?.(pOff + pSpan);
      return out;
    }

    const maxSliceBytes = 16 * 1024 * 1024;
    const rowBytes = outW * 4;
    const maxSliceRows = Math.max(1, Math.floor(maxSliceBytes / rowBytes));
    const tasks = [];
    for (const s of strips) {
      for (let dy = 0; dy < s.h; dy += maxSliceRows) {
        const h = Math.min(maxSliceRows, s.h - dy);
        const y0 = s.y0 + dy;
        tasks.push({ tiles: dy === 0 ? s.tiles : null, y0, h, byteOff: y0 * rowBytes, byteLen: h * rowBytes });
      }
    }

    let maxTaskBytes = 0;
    for (const t of tasks) if (t.byteLen > maxTaskBytes) maxTaskBytes = t.byteLen;
    const ringSize = Math.min(tasks.length, 4);
    const pbos = this._ensurePbos(ringSize, maxTaskBytes);
    const inFlight = new Array(ringSize).fill(null);

    const kickTask = (idx, slotIdx) => {
      const task = tasks[idx];
      if (task.tiles) this._runTiles(task.tiles, finalSrcTex, finalSrcW, finalSrcH, outTarget.fbo);
      gl.bindFramebuffer(gl.FRAMEBUFFER, outTarget.fbo);
      gl.pixelStorei(gl.PACK_ALIGNMENT, 4);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbos[slotIdx]);
      gl.readPixels(0, task.y0, outW, task.h, gl.RGBA, gl.UNSIGNED_BYTE, 0);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      gl.flush();
      inFlight[slotIdx] = { task, pbo: pbos[slotIdx] };
    };

    try {
      for (let i = 0; i < ringSize; i++) kickTask(i, i);
      for (let i = 0; i < tasks.length; i++) {
        if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
        const slotIdx = i % ringSize;
        const job = inFlight[slotIdx];
        inFlight[slotIdx] = null;
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, job.pbo);
        gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, out.subarray(job.task.byteOff, job.task.byteOff + job.task.byteLen));
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        options.onProgress?.(pOff + ((i + 1) / tasks.length) * pSpan);
        const nextIdx = i + ringSize;
        if (nextIdx < tasks.length) {
          if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
          kickTask(nextIdx, slotIdx);
        }
      }
      return out;
    } catch (err) {
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      throw err;
    }
  }

  upscaleRgba(rgba, width, height, options = {}) {
    return this._enqueue(() => {
      const srcBytes = rgba instanceof Uint8Array ? rgba : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
      return this._upscale(srcBytes, width, height, options.scale ?? this._modelScale, options);
    });
  }

  async upscaleToImageData(source, options = {}) {
    const scale = options.scale ?? this._modelScale;
    const imgData = sourceToImageData(source);
    const outRgba = await this.upscaleRgba(imgData.data, imgData.width, imgData.height, options);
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

  renderToCanvas(source, canvas, options = {}) {
    return this._enqueue(async () => {
      const scale = options.scale ?? this._modelScale;
      const split = options.split ?? 0;
      const srcData = sourceToImageData(source);
      const srcBytes = new Uint8Array(srcData.data.buffer, srcData.data.byteOffset, srcData.data.byteLength);
      const plan = this._preparePass(srcBytes, srcData.width, srcData.height, scale, options);
      const outW = srcData.width * scale;
      const outH = srcData.height * scale;

      if (canvas.width !== outW || canvas.height !== outH) {
        canvas.width = outW;
        canvas.height = outH;
      }

      if (!plan) {
        if (canvas === this.gl.canvas) {
          throw new Error("Output dimensions exceed WebGL 2 MAX_TEXTURE_SIZE.");
        }
        const outRgba = await this._upscale(srcBytes, srcData.width, srcData.height, scale, options);
        canvas.getContext("2d").putImageData(new ImageData(outRgba, outW, outH), 0, 0);
        return { width: outW, height: outH };
      }

      const { chained, tiles1, tiles2, srcTex, midTarget, outTarget } = plan;
      if (chained) {
        this._runTiles(tiles1, srcTex, srcData.width, srcData.height, midTarget.fbo);
        this._runTiles(tiles2, midTarget.tex, srcData.width * 2, srcData.height * 2, outTarget.fbo);
      } else {
        this._runTiles(tiles1, srcTex, srcData.width, srcData.height, outTarget.fbo);
      }

      this.presentOnly(canvas, split);
      options.onProgress?.(1);
      return { width: outW, height: outH };
    });
  }

  presentOnly(canvas, split = 0) {
    if (this._destroyed || !this._srcTex || !this._outTex) return;
    const gl = this.gl;
    if (canvas === gl.canvas) {
      const p = this._compiled.present;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.useProgram(p.prog);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this._srcTex);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this._outTex);
      gl.uniform1f(p.locs.uSplit, split);
      gl.uniform2f(p.locs.uCanvasSize, canvas.width, canvas.height);
      gl.bindVertexArray(this._vao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      return;
    }
    if (gl.canvas.width !== canvas.width || gl.canvas.height !== canvas.height) {
      gl.canvas.width = canvas.width;
      gl.canvas.height = canvas.height;
    }
    this.presentOnly(gl.canvas, split);
    canvas.getContext("2d").drawImage(gl.canvas, 0, 0);
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    const gl = this.gl;
    this._destroyScratch();
    for (const ubo of this._weightUbos) gl.deleteBuffer(ubo);
    for (const pbo of this._pbos) gl.deleteBuffer(pbo);
    this._pbos = [];
    for (const prog of this._compiled.programs) gl.deleteProgram(prog);
    if (this._vao) gl.deleteVertexArray(this._vao);
    if (this._srcTex) gl.deleteTexture(this._srcTex);
    if (this._midFbo) gl.deleteFramebuffer(this._midFbo);
    if (this._midTex) gl.deleteTexture(this._midTex);
    if (this._outFbo) gl.deleteFramebuffer(this._outFbo);
    if (this._outTex) gl.deleteTexture(this._outTex);
    this._srcTex = null;
    this._outTex = null;
    if (this._ownsContext) gl.getExtension("WEBGL_lose_context")?.loseContext();
  }
}
