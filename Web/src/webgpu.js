// SPDX-FileCopyrightText: 2026 perennialtech contributors
// SPDX-License-Identifier: MIT

/**
 * Overlap-tiled WebGPU ArtCNN clean-still RGB upscaler (2x and native/chained 4x).
 * Supports f32 and shader-f16 pipelines, bilinear and Catmull-Rom skip paths,
 * shrinking active halos, wave-uniform Winograd F(2,3), pipelined strip readback,
 * and zero-readback GPU canvas presentation.
 */

import { float16ToFloat32 } from "./color.js";
import {
  buildBufferToTextureShader,
  buildConvDenseShader,
  buildConvIn3Shader,
  buildConvWinogradF23Shader,
  buildFinalD2SRgbOutShader,
  buildFinalD2SWinogradF23Shader,
  buildPresentShader,
  d2sDispatchConfig,
  denseDispatchConfig,
  WG_X,
  WG_Y,
} from "./shaders.js";
import { planTiles } from "./tiling.js";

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

const _f32View = new Float32Array(1);
const _u32View = new Uint32Array(_f32View.buffer);

function float32ToFloat16Bits(val) {
  _f32View[0] = val;
  const x = _u32View[0];
  const sign = (x >> 16) & 0x8000;
  const exp = ((x >> 23) & 0xff) - 127 + 15;
  let frac = x & 0x007fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    frac |= 0x00800000;
    const shift = 14 - exp;
    return sign | ((frac + (1 << (shift - 1)) - 1 + ((frac >> shift) & 1)) >> shift);
  }
  if (exp >= 31) return sign | 0x7c00 | (exp === 143 && frac ? 0x0200 : 0);
  return sign | ((exp << 10) + ((frac + 0x00000fff + ((frac >> 13) & 1)) >> 13));
}

function packLayerParams(slice, preluSlopes, useF16) {
  if (!preluSlopes) return slice;
  const combined = new Uint8Array(slice.byteLength + preluSlopes.length * (useF16 ? 2 : 4));
  combined.set(slice, 0);
  if (useF16) {
    const out = new Uint16Array(combined.buffer, slice.byteLength, preluSlopes.length);
    for (let i = 0; i < preluSlopes.length; i++) out[i] = float32ToFloat16Bits(preluSlopes[i]);
  } else {
    new Float32Array(combined.buffer, slice.byteLength, preluSlopes.length).set(preluSlopes);
  }
  return combined;
}

/**
 * Transform packed 3x3 conv weights into linear wave-group Winograd F(2x2, 3x3) layout:
 *   [0 .. cOutV4): biases, [..]: U[wave][pGroup][z][fk][pi][col0..3], [..]: optional PReLU slopes.
 */
function packWinogradF23Params(slice, cInV4, cOutV4, preluSlopes, useF16, pBlk = cOutV4) {
  const src = useF16
    ? float16ToFloat32(new Uint16Array(slice.buffer, slice.byteOffset, slice.byteLength / 2))
    : new Float32Array(slice.buffer, slice.byteOffset, slice.byteLength / 4);

  const biasFloats = cOutV4 * 4;
  const uFloats = 16 * cInV4 * cOutV4 * 16;
  const totalFloats = biasFloats + uFloats + (preluSlopes ? biasFloats : 0);
  const f32Out = new Float32Array(totalFloats);
  f32Out.set(src.subarray(0, biasFloats), 0);

  const gz = cOutV4 / pBlk;
  const zStride = 4 * pBlk * 16;
  const waveStride = gz * cInV4 * zStride;
  const fkStride = pBlk * 16;
  const t = new Float32Array(12); // T = G * g (4x3)

  for (let p = 0; p < cOutV4; p++) {
    const pGroup = Math.floor(p / pBlk);
    const pi = p - pGroup * pBlk;
    for (let z = 0; z < cInV4; z++) {
      const srcBase = biasFloats + (p * cInV4 + z) * 144;
      const baseW0 = biasFloats + (pGroup * cInV4 + z) * zStride + pi * 16;
      for (let lane = 0; lane < 16; lane++) {
        for (let kx = 0; kx < 3; kx++) {
          const g0 = src[srcBase + kx * 16 + lane];
          const g1 = src[srcBase + (3 + kx) * 16 + lane];
          const g2 = src[srcBase + (6 + kx) * 16 + lane];
          t[kx] = g0;
          t[3 + kx] = 0.5 * (g0 + g1 + g2);
          t[6 + kx] = 0.5 * (g0 - g1 + g2);
          t[9 + kx] = g2;
        }
        for (let w = 0; w < 4; w++) {
          const t0 = t[w * 3];
          const t1 = t[w * 3 + 1];
          const t2 = t[w * 3 + 2];
          const d = baseW0 + w * waveStride + lane;
          f32Out[d] = t0;
          f32Out[d + fkStride] = 0.5 * (t0 + t1 + t2);
          f32Out[d + 2 * fkStride] = 0.5 * (t0 - t1 + t2);
          f32Out[d + 3 * fkStride] = t2;
        }
      }
    }
  }

  if (preluSlopes) f32Out.set(preluSlopes, biasFloats + uFloats);
  if (!useF16) return new Uint8Array(f32Out.buffer);
  const u16Out = new Uint16Array(totalFloats);
  for (let i = 0; i < totalFloats; i++) u16Out[i] = float32ToFloat16Bits(f32Out[i]);
  return new Uint8Array(u16Out.buffer);
}

function cropRgba(rgba, width, sx, sy, sw, sh) {
  const out = new Uint8Array(sw * sh * 4);
  for (let y = 0; y < sh; y++) {
    const srcOff = ((sy + y) * width + sx) * 4;
    out.set(rgba.subarray(srcOff, srcOff + sw * 4), y * sw * 4);
  }
  return out;
}

function createComputeBindGroupLayouts(device) {
  const ro = "read-only-storage";
  const rw = "storage";
  const specs = {
    conv4: [ro, ro, rw],
    conv5: [ro, ro, rw, ro],
    d2s5: [ro, ro, ro, rw],
    d2s6: [ro, ro, ro, rw, ro],
  };
  return Object.fromEntries(
    Object.entries(specs).map(([name, types]) => [
      name,
      device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true } },
          ...types.map((type, i) => ({ binding: i + 1, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
        ],
      }),
    ]),
  );
}

const _subgroupIdSupportCache = new WeakMap();

async function supportsSubgroupId(device) {
  const cached = _subgroupIdSupportCache.get(device);
  if (cached !== undefined) return cached;
  let ok = false;
  try {
    device.pushErrorScope("validation");
    const mod = device.createShaderModule({
      code: `enable subgroups;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(subgroup_id) sgId: u32, @builtin(subgroup_size) sgSize: u32, @builtin(subgroup_invocation_id) sgLane: u32) {
  let _v = sgId * sgSize + sgLane;
}`,
    });
    const info = await mod.getCompilationInfo();
    const err = await device.popErrorScope();
    ok = !err && !info.messages.some((m) => m.type === "error");
  } catch {
    ok = false;
  }
  _subgroupIdSupportCache.set(device, ok);
  return ok;
}

export class WebGPUUpscaler {
  constructor(device, model, layers, weightBuffers, layouts, hasMixGlobal, useF16) {
    this.backend = "webgpu";
    this.precision = useF16 ? "f16" : "f32";
    this.device = device;
    this.model = model;
    this._useF16 = useF16;
    this._modelScale = model.manifest.scale || 2;
    this._hasMixGlobal = hasMixGlobal;
    this._layers = layers;
    this._weightBuffers = weightBuffers;
    this._layouts = layouts;
    this._uniformAlign = Math.max(256, device.limits.minUniformBufferOffsetAlignment || 256);
    this._uniformStrideU32 = this._uniformAlign >>> 2;

    this._sampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });
    this._presentUniform = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._presentModule = device.createShaderModule({ code: buildPresentShader() });
    this._presentPipelines = new Map();
    this._bufToTexPipeline = null;
    this._bufToTexUniform = null;
    this._canvasContexts = new WeakMap();

    this._scratch = null;
    this._uniformBuf = null;
    this._uniformCapacitySlots = 0;
    this._uniformStaging = null;
    this._bufs = new Map();
    this._stripReadbackBufs = [];
    this._stripReadbackBytes = 0;

    this._entryBindGroup = null;
    this._entryBindKey = null;
    this._d2sBindGroup = null;
    this._d2sBindKey = null;

    this._presentSrcTex = null;
    this._presentUpTex = null;
    this._presentW = 0;
    this._presentH = 0;
    this._destroyed = false;
    this._queue = Promise.resolve();
  }

  static async create(model, options = {}) {
    if (!navigator.gpu) throw new Error("WebGPU is not available in this browser.");
    const wantF16 = model.precision === "f16";
    let adapterSubgroupMax = null;
    const device =
      options.device ||
      (await (async () => {
        const adapter = await navigator.gpu.requestAdapter({
          powerPreference: options.powerPreference || "high-performance",
        });
        if (!adapter) throw new Error("No compatible WebGPU adapter found.");
        if (wantF16 && !adapter.features.has("shader-f16")) {
          throw new Error("This WebGPU adapter does not support shader-f16 for FP16 weights.");
        }
        adapterSubgroupMax = adapter.info?.subgroupMaxSize ?? null;
        const requiredFeatures = [];
        if (wantF16) requiredFeatures.push("shader-f16");
        if (adapter.features.has("subgroups")) requiredFeatures.push("subgroups");
        const desc = {};
        if (requiredFeatures.length) desc.requiredFeatures = requiredFeatures;
        if (adapter.limits?.maxComputeWorkgroupStorageSize > 16384) {
          desc.requiredLimits = {
            maxComputeWorkgroupStorageSize: Math.min(adapter.limits.maxComputeWorkgroupStorageSize, 32768),
          };
        }
        return adapter.requestDevice(Object.keys(desc).length ? desc : undefined);
      })());

    if (wantF16 && !device.features.has("shader-f16")) {
      throw new Error("Provided GPUDevice does not have shader-f16 enabled.");
    }

    const subgroupMax =
      device.adapterInfo?.subgroupMaxSize ?? adapterSubgroupMax ?? options.subgroupMaxSize ?? Infinity;
    const useSubgroups =
      device.features.has("subgroups") && subgroupMax <= 64 && (await supportsSubgroupId(device));
    const maxWgStorage = device.limits?.maxComputeWorkgroupStorageSize || 16384;

    const { manifest, weights } = model;
    const modelScale = manifest.scale || 2;
    const skipMode = manifest.skip_mode || "bilinear";
    const rawBytes = new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength);
    const hasMixGlobal = manifest.layers.some((layer) => layer.role === "mix_global");
    const layouts = createComputeBindGroupLayouts(device);
    const pLayouts = Object.fromEntries(
      Object.entries(layouts).map(([k, l]) => [k, device.createPipelineLayout({ bindGroupLayouts: [l] })]),
    );

    const weightBuffers = [];
    const pipelineCache = new Map();
    const layerEntries = [];

    const compile = (key, layout, buildCode) => {
      let p = pipelineCache.get(key);
      if (!p) {
        const module = device.createShaderModule({ code: buildCode() });
        p = device.createComputePipelineAsync({ layout, compute: { module, entryPoint: "main" } });
        pipelineCache.set(key, p);
      }
      return p;
    };

    for (const layer of manifest.layers) {
      const offset = wantF16 ? layer.byte_offset_f16 : layer.byte_offset;
      const length = wantF16 ? layer.byte_length_f16 : layer.byte_length;
      const slice = rawBytes.subarray(offset, offset + length);
      const slopes = layer.activation === "prelu" && layer.prelu_slopes ? layer.prelu_slopes : null;
      const cInV4 = layer.c_in / 4;
      const cOutV4 = layer.c_out / 4;
      let dispatch;
      let packed;
      let pipeline;

      if (layer.role === "entry") {
        dispatch = { outTileX: WG_X, outTileY: WG_Y, gz: 1, winograd: false };
        packed = packLayerParams(slice, slopes, wantF16);
        const key = `in3:${layer.c_out}:${layer.activation}:${Boolean(slopes)}:${manifest.leaky_slope}:${wantF16}`;
        pipeline = compile(key, pLayouts.conv4, () =>
          buildConvIn3Shader({ cOutV4, activation: layer.activation, leakySlope: manifest.leaky_slope, preluSlopes: slopes, useF16: wantF16 }),
        );
      } else if (layer.role === "features_d2s") {
        dispatch = d2sDispatchConfig({ cInV4, scale: modelScale, skipMode, useF16: wantF16, maxWorkgroupStorageBytes: maxWgStorage });
        const d2sLayout = hasMixGlobal ? pLayouts.d2s5 : pLayouts.d2s6;
        const baseOpts = { cInV4, scale: modelScale, inputSkip: manifest.input_skip, skipMode, fuseSkip: !hasMixGlobal, useF16: wantF16 };
        if (dispatch.winograd) {
          packed = packWinogradF23Params(slice, cInV4, cOutV4, null, wantF16, cOutV4);
          const key = `d2sWino23:${layer.c_in}:${modelScale}:${manifest.input_skip}:${skipMode}:${!hasMixGlobal}:${wantF16}:${useSubgroups}:${maxWgStorage >= 32768}`;
          pipeline = compile(key, d2sLayout, () =>
            buildFinalD2SWinogradF23Shader({ ...baseOpts, useSubgroups, maxWorkgroupStorageBytes: maxWgStorage }),
          );
        } else {
          packed = packLayerParams(slice, null, wantF16);
          const key = `d2s:${layer.c_in}:${modelScale}:${manifest.input_skip}:${skipMode}:${!hasMixGlobal}:${wantF16}`;
          pipeline = compile(key, d2sLayout, () => buildFinalD2SRgbOutShader(baseOpts));
        }
      } else {
        const residualAdd = Boolean(layer.residual_add) || layer.role === "mix_global";
        dispatch = denseDispatchConfig({ cInV4, cOutV4, useF16: wantF16 });
        const convLayout = residualAdd ? pLayouts.conv5 : pLayouts.conv4;
        const baseOpts = { cInV4, cOutV4, activation: layer.activation, leakySlope: manifest.leaky_slope, preluSlopes: slopes, residualAdd, useF16: wantF16 };
        if (dispatch.winograd) {
          packed = packWinogradF23Params(slice, cInV4, cOutV4, slopes, wantF16, dispatch.pBlk);
          const key = `wino23:${layer.c_in}:${layer.c_out}:${layer.activation}:${Boolean(slopes)}:${manifest.leaky_slope}:${residualAdd}:${wantF16}:${useSubgroups}:${maxWgStorage >= 32768}`;
          pipeline = compile(key, convLayout, () =>
            buildConvWinogradF23Shader({ ...baseOpts, useSubgroups, maxWorkgroupStorageBytes: maxWgStorage }),
          );
        } else {
          packed = packLayerParams(slice, slopes, wantF16);
          const key = `dense:${layer.c_in}:${layer.c_out}:${layer.activation}:${Boolean(slopes)}:${manifest.leaky_slope}:${residualAdd}:${wantF16}`;
          pipeline = compile(key, convLayout, () => buildConvDenseShader(baseOpts));
        }
      }

      const buf = device.createBuffer({ size: packed.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buf, 0, packed);
      weightBuffers.push(buf);
      layerEntries.push({ dispatch, pipeline });
    }

    const resolvedLayers = await Promise.all(
      layerEntries.map(async ({ dispatch, pipeline }) => ({ dispatch, pipeline: await pipeline })),
    );
    return new WebGPUUpscaler(device, model, resolvedLayers, weightBuffers, layouts, hasMixGlobal, wantF16);
  }

  _enqueue(fn) {
    const next = this._queue.then(fn, fn);
    this._queue = next.catch(() => {});
    return next;
  }

  _ensureBuf(name, bytes, usage) {
    const cur = this._bufs.get(name);
    if (cur && cur.bytes >= bytes) return cur.buf;
    cur?.buf.destroy();
    const buf = this.device.createBuffer({ size: bytes, usage });
    this._bufs.set(name, { buf, bytes });
    return buf;
  }

  _invalidateBindGroups() {
    this._entryBindGroup = null;
    this._entryBindKey = null;
    this._d2sBindGroup = null;
    this._d2sBindKey = null;
    if (this._scratch) this._scratch.midBindGroups = null;
  }

  _ensureUniformBuffer(neededSlots) {
    if (this._uniformBuf && this._uniformCapacitySlots >= neededSlots) return;
    this._uniformBuf?.destroy();
    const cap = Math.max(neededSlots, 64);
    this._uniformBuf = this.device.createBuffer({
      size: cap * this._uniformAlign,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._uniformCapacitySlots = cap;
    this._uniformStaging = new Uint32Array(cap * this._uniformStrideU32);
    this._invalidateBindGroups();
  }

  _ensureScratch(maxTilePixels) {
    const featBytes = maxTilePixels * (this.model.manifest.filters / 4) * (this._useF16 ? 8 : 16);
    if (!this._scratch || this._scratch.featBytes < featBytes) {
      if (this._scratch) {
        for (const k of ["skipBuf", "bufA", "bufB", "bufC"]) this._scratch[k].destroy();
      }
      const mk = () => this.device.createBuffer({ size: featBytes, usage: GPUBufferUsage.STORAGE });
      this._scratch = { featBytes, skipBuf: mk(), bufA: mk(), bufB: mk(), bufC: mk(), midBindGroups: null, finalInBuf: null };
      this._invalidateBindGroups();
    }

    if (!this._scratch.midBindGroups) {
      const { skipBuf, bufA, bufB, bufC } = this._scratch;
      const layers = this.model.manifest.layers;
      const midBindGroups = new Array(layers.length).fill(null);
      const uEntry = { binding: 0, resource: { buffer: this._uniformBuf, offset: 0, size: 48 } };
      let curBuf = skipBuf;
      let resAnchor = skipBuf;

      const makeDenseBg = (idx, inBuf, outBuf, resBuf) => {
        const entries = [
          uEntry,
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: this._weightBuffers[idx] } },
          { binding: 3, resource: { buffer: outBuf } },
        ];
        if (resBuf) entries.push({ binding: 4, resource: { buffer: resBuf } });
        return this.device.createBindGroup({ layout: resBuf ? this._layouts.conv5 : this._layouts.conv4, entries });
      };

      for (let i = 0; i < layers.length; i++) {
        const role = layers[i].role;
        if (role === "entry") {
          curBuf = skipBuf;
        } else if (role === "res_conv1") {
          resAnchor = curBuf;
          midBindGroups[i] = makeDenseBg(i, curBuf, bufC, null);
          curBuf = bufC;
        } else if (role === "res_conv2") {
          const dst = resAnchor === bufA ? bufB : bufA;
          midBindGroups[i] = makeDenseBg(i, curBuf, dst, resAnchor);
          curBuf = dst;
        } else if (role === "mix_global") {
          const dst = curBuf === bufA ? bufB : bufA;
          midBindGroups[i] = makeDenseBg(i, curBuf, dst, skipBuf);
          curBuf = dst;
        } else if (role === "features_d2s") {
          this._scratch.finalInBuf = curBuf;
        } else {
          const dst = curBuf === bufA ? bufB : bufA;
          midBindGroups[i] = makeDenseBg(i, curBuf, dst, null);
          curBuf = dst;
        }
      }
      this._scratch.midBindGroups = midBindGroups;
    }
    return this._scratch;
  }

  _getEntryBindGroup(srcBuf) {
    if (this._entryBindGroup && this._entryBindKey === srcBuf) return this._entryBindGroup;
    this._entryBindGroup = this.device.createBindGroup({
      layout: this._layouts.conv4,
      entries: [
        { binding: 0, resource: { buffer: this._uniformBuf, offset: 0, size: 48 } },
        { binding: 1, resource: { buffer: srcBuf } },
        { binding: 2, resource: { buffer: this._weightBuffers[0] } },
        { binding: 3, resource: { buffer: this._scratch.skipBuf } },
      ],
    });
    this._entryBindKey = srcBuf;
    return this._entryBindGroup;
  }

  _getD2SBindGroup(srcBuf, outBuf) {
    if (this._d2sBindGroup && this._d2sBindKey?.src === srcBuf && this._d2sBindKey?.out === outBuf) {
      return this._d2sBindGroup;
    }
    const lastIdx = this.model.manifest.layers.length - 1;
    const entries = [
      { binding: 0, resource: { buffer: this._uniformBuf, offset: 0, size: 48 } },
      { binding: 1, resource: { buffer: this._scratch.finalInBuf } },
      { binding: 2, resource: { buffer: this._weightBuffers[lastIdx] } },
      { binding: 3, resource: { buffer: srcBuf } },
      { binding: 4, resource: { buffer: outBuf } },
    ];
    if (!this._hasMixGlobal) entries.push({ binding: 5, resource: { buffer: this._scratch.skipBuf } });
    this._d2sBindGroup = this.device.createBindGroup({
      layout: this._hasMixGlobal ? this._layouts.d2s5 : this._layouts.d2s6,
      entries,
    });
    this._d2sBindKey = { src: srcBuf, out: outBuf };
    return this._d2sBindGroup;
  }

  _ensureStripReadbackBufs(count, bytesEach) {
    if (this._stripReadbackBufs.length >= count && this._stripReadbackBytes >= bytesEach) {
      return this._stripReadbackBufs;
    }
    for (const buf of this._stripReadbackBufs) buf.destroy();
    this._stripReadbackBufs = Array.from({ length: count }, () =>
      this.device.createBuffer({ size: bytesEach, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }),
    );
    this._stripReadbackBytes = bytesEach;
    return this._stripReadbackBufs;
  }

  _planPassUniforms(tiles, width, outW, slotBase) {
    const numLayers = this._layers.length;
    const stride = this._uniformStrideU32;
    const u = this._uniformStaging;
    let slot = slotBase;
    for (const t of tiles) {
      for (let l = 0; l < numLayers; l++) {
        const rem = numLayers - 1 - l;
        const actX = Math.max(0, t.validX - rem);
        const actY = Math.max(0, t.validY - rem);
        const actW = Math.min(t.srcW, t.validX + t.validW + rem) - actX;
        const actH = Math.min(t.srcH, t.validY + t.validH + rem) - actY;
        const base = slot * stride;
        u[base] = t.srcW;
        u[base + 1] = t.srcH;
        u[base + 2] = actX;
        u[base + 3] = actY;
        u[base + 4] = actW;
        u[base + 5] = actH;
        u[base + 6] = t.srcX;
        u[base + 7] = t.srcY;
        u[base + 8] = width;
        u[base + 9] = t.dstX;
        u[base + 10] = t.dstY;
        u[base + 11] = outW;
        slot++;
      }
    }
    return slot;
  }

  _encodePassCompute(pass, tileCount, srcBuf, outBuf, slotBase) {
    const layers = this._layers;
    const numLayers = layers.length;
    const align = this._uniformAlign;
    const stride = this._uniformStrideU32;
    const u = this._uniformStaging;
    const entryBg = this._getEntryBindGroup(srcBuf);
    const midBgs = this._scratch.midBindGroups;
    const d2sBg = this._getD2SBindGroup(srcBuf, outBuf);
    const dynOffset = [0];
    let slot = slotBase;

    for (let ti = 0; ti < tileCount; ti++) {
      for (let l = 0; l < numLayers; l++) {
        const entry = layers[l];
        const d = entry.dispatch;
        const base = slot * stride;
        const parX = d.winograd ? (u[base + 6] + u[base + 2]) & 1 : 0;
        const parY = d.winograd ? (u[base + 7] + u[base + 3]) & 1 : 0;
        dynOffset[0] = slot * align;
        pass.setPipeline(entry.pipeline);
        pass.setBindGroup(0, l === 0 ? entryBg : l === numLayers - 1 ? d2sBg : midBgs[l], dynOffset);
        pass.dispatchWorkgroups(
          Math.ceil((u[base + 4] + parX) / d.outTileX),
          Math.ceil((u[base + 5] + parY) / d.outTileY),
          d.gz,
        );
        slot++;
      }
    }
    return slot;
  }

  /**
   * Plan tile grids, size GPU scratch/storage buffers, and upload uniforms + source RGBA
   * for single-pass or GPU-resident chained-4x execution. Returns null if buffers exceed device limits.
   */
  _prepareExecution(srcBytes, width, height, scale, options) {
    const modelScale = this._modelScale;
    const chained = modelScale === 2 && scale === 4;
    if (scale !== modelScale && !chained) {
      throw new Error(`Unsupported scale: ${scale} for ${modelScale}x model.`);
    }
    const midW = width * 2;
    const midH = height * 2;
    const outW = width * scale;
    const outH = height * scale;
    const inBytes = width * height * 4;
    const midBytes = midW * midH * 4;
    const outBytes = outW * outH * 4;
    const maxStorage = this.device.limits.maxStorageBufferBindingSize;
    if (inBytes > maxStorage || outBytes > maxStorage || (chained && midBytes > maxStorage)) {
      return null;
    }

    const tileSize = options.tileSize ?? 256;
    const overlap = options.overlap ?? Math.max(2, this.model.manifest.receptive_radius || 8);
    const tiles1 = planTiles(width, height, tileSize, overlap);
    const tiles2 = chained ? planTiles(midW, midH, tileSize, overlap) : null;

    let maxTilePixels = 0;
    for (const t of tiles1) maxTilePixels = Math.max(maxTilePixels, t.srcW * t.srcH);
    if (tiles2) for (const t of tiles2) maxTilePixels = Math.max(maxTilePixels, t.srcW * t.srcH);

    const totalSlots = (tiles1.length + (tiles2?.length || 0)) * this._layers.length;
    this._ensureUniformBuffer(totalSlots);
    this._ensureScratch(maxTilePixels);

    const srcBuf = this._ensureBuf("src", inBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const midBuf = chained ? this._ensureBuf("mid", midBytes, GPUBufferUsage.STORAGE) : null;
    const outBuf = this._ensureBuf("out", outBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);

    const slotAfter1 = this._planPassUniforms(tiles1, width, chained ? midW : outW, 0);
    if (tiles2) this._planPassUniforms(tiles2, midW, outW, slotAfter1);

    this.device.queue.writeBuffer(this._uniformBuf, 0, this._uniformStaging.buffer, 0, totalSlots * this._uniformAlign);
    this.device.queue.writeBuffer(srcBuf, 0, srcBytes.buffer, srcBytes.byteOffset, inBytes);

    return { chained, tiles1, tiles2, slotAfter1, srcBuf, midBuf, outBuf, outW, outH, outBytes };
  }

  _groupTileStrips(tiles, modelScale, outW, slotBase) {
    const numLayers = this._layers.length;
    const strips = [];
    let cur = null;
    let slot = slotBase;
    for (const t of tiles) {
      if (!cur || cur.dstY !== t.dstY) {
        cur = {
          dstY: t.dstY,
          byteOff: t.dstY * modelScale * outW * 4,
          byteLen: t.validH * modelScale * outW * 4,
          slotStart: slot,
          tileCount: 0,
        };
        strips.push(cur);
      }
      cur.tileCount++;
      slot += numLayers;
    }
    return strips;
  }

  /**
   * Execute tiles in horizontal strips with a bounded ring of MAP_READ buffers so GPU compute,
   * PCIe DMA readback, and CPU copies overlap across strips (also handles single-strip directly).
   */
  async _runPipelinedStrips(strips, srcBuf, outBuf, outByteLen, options, progressOffset, progressSpan, prePassEncoder = null) {
    let maxStripBytes = 0;
    for (const s of strips) if (s.byteLen > maxStripBytes) maxStripBytes = s.byteLen;
    const ringSize = Math.min(strips.length, 4);
    const ring = this._ensureStripReadbackBufs(ringSize, maxStripBytes);
    const singleStrip = strips.length === 1;
    let out = singleStrip ? null : new Uint8ClampedArray(outByteLen);
    const inFlight = new Array(ringSize).fill(null);

    const submitStrip = (sIdx, slotIdx, extraPreEncoder = null) => {
      const strip = strips[sIdx];
      const rb = ring[slotIdx];
      const encoder = extraPreEncoder || this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      this._encodePassCompute(pass, strip.tileCount, srcBuf, outBuf, strip.slotStart);
      pass.end();
      encoder.copyBufferToBuffer(outBuf, strip.byteOff, rb, 0, strip.byteLen);
      this.device.queue.submit([encoder.finish()]);
      inFlight[slotIdx] = { strip, rb, mapPromise: rb.mapAsync(GPUMapMode.READ, 0, strip.byteLen) };
    };

    try {
      for (let s = 0; s < ringSize; s++) submitStrip(s, s, s === 0 ? prePassEncoder : null);
      for (let s = 0; s < strips.length; s++) {
        const slotIdx = s % ringSize;
        const job = inFlight[slotIdx];
        inFlight[slotIdx] = null;
        await job.mapPromise;
        try {
          if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
          const range = job.rb.getMappedRange(0, job.strip.byteLen);
          if (singleStrip) {
            out = new Uint8ClampedArray(range.slice(0));
          } else {
            out.set(new Uint8Array(range), job.strip.byteOff);
          }
        } finally {
          job.rb.unmap();
        }
        options.onProgress?.(progressOffset + ((s + 1) / strips.length) * progressSpan);
        const nextIdx = s + ringSize;
        if (nextIdx < strips.length) {
          if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
          submitStrip(nextIdx, slotIdx);
        }
      }
      return out;
    } catch (err) {
      await Promise.allSettled(
        inFlight.map(async (job) => {
          if (!job) return;
          try {
            await job.mapPromise;
            job.rb.unmap();
          } catch {}
        }),
      );
      throw err;
    }
  }

  async _upscale(srcBytes, width, height, scale, options = {}, progressOffset = 0, progressSpan = 1) {
    if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
    const plan = this._prepareExecution(srcBytes, width, height, scale, options);
    if (plan) {
      if (plan.chained) {
        const strips2 = this._groupTileStrips(plan.tiles2, 2, plan.outW, plan.slotAfter1);
        const preEnc = this.device.createCommandEncoder();
        const pass1 = preEnc.beginComputePass();
        this._encodePassCompute(pass1, plan.tiles1.length, plan.srcBuf, plan.midBuf, 0);
        pass1.end();
        return this._runPipelinedStrips(
          strips2,
          plan.midBuf,
          plan.outBuf,
          plan.outBytes,
          options,
          progressOffset + 0.25 * progressSpan,
          0.75 * progressSpan,
          preEnc,
        );
      }
      const strips = this._groupTileStrips(plan.tiles1, this._modelScale, plan.outW, 0);
      return this._runPipelinedStrips(strips, plan.srcBuf, plan.outBuf, plan.outBytes, options, progressOffset, progressSpan);
    }

    // Fallback for ultra-large images exceeding maxStorageBufferBindingSize.
    const modelScale = this._modelScale;
    if (modelScale === 2 && scale === 4) {
      const mid = await this._upscale(srcBytes, width, height, 2, options, progressOffset, 0.25 * progressSpan);
      return this._upscale(mid, width * 2, height * 2, 2, options, progressOffset + 0.25 * progressSpan, 0.75 * progressSpan);
    }

    const tileSize = options.tileSize ?? 256;
    const overlap = options.overlap ?? Math.max(2, this.model.manifest.receptive_radius || 8);
    const tiles = planTiles(width, height, tileSize, overlap);
    if (tiles.length === 1) throw new Error("Tile exceeds GPU maxStorageBufferBindingSize.");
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
      const vx = t.validX * modelScale;
      const vy = t.validY * modelScale;
      const vw = t.validW * modelScale;
      const vh = t.validH * modelScale;
      const dx = t.dstX * modelScale;
      const dy = t.dstY * modelScale;
      for (let y = 0; y < vh; y++) {
        const srcOff = ((vy + y) * tOutW + vx) * 4;
        out.set(tileOut.subarray(srcOff, srcOff + vw * 4), ((dy + y) * outW + dx) * 4);
      }
      options.onProgress?.(progressOffset + ((i + 1) / tiles.length) * progressSpan);
    }
    return out;
  }

  upscaleRgba(rgba, width, height, options = {}) {
    return this._enqueue(() => {
      if (this._destroyed) throw new Error("Upscaler has been destroyed.");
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

  _getPresentPipeline(format) {
    let pipeline = this._presentPipelines.get(format);
    if (!pipeline) {
      pipeline = this.device.createRenderPipeline({
        layout: "auto",
        vertex: { module: this._presentModule, entryPoint: "vsMain" },
        fragment: { module: this._presentModule, entryPoint: "fsMain", targets: [{ format }] },
        primitive: { topology: "triangle-list" },
      });
      this._presentPipelines.set(format, pipeline);
    }
    return pipeline;
  }

  _ensurePresentTextures(srcW, srcH, outW, outH) {
    if (
      this._presentSrcTex &&
      this._presentUpTex &&
      this._presentW === outW &&
      this._presentH === outH &&
      this._presentSrcTex.width === srcW &&
      this._presentSrcTex.height === srcH
    ) {
      return;
    }
    this._presentSrcTex?.destroy();
    this._presentUpTex?.destroy();
    this._presentSrcTex = this.device.createTexture({
      size: [srcW, srcH, 1],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this._presentUpTex = this.device.createTexture({
      size: [outW, outH, 1],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.STORAGE_BINDING,
    });
    this._presentW = outW;
    this._presentH = outH;
  }

  _encodeBufToTexture(encoder, buf, tex, width, height) {
    const bytesPerRow = width * 4;
    if ((bytesPerRow & 255) === 0) {
      encoder.copyBufferToTexture({ buffer: buf, offset: 0, bytesPerRow, rowsPerImage: height }, { texture: tex }, [width, height, 1]);
      return;
    }
    if (!this._bufToTexPipeline) {
      const mod = this.device.createShaderModule({ code: buildBufferToTextureShader() });
      this._bufToTexPipeline = this.device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "main" } });
      this._bufToTexUniform = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    }
    this.device.queue.writeBuffer(this._bufToTexUniform, 0, new Uint32Array([width, height, 0, 0]));
    const bg = this.device.createBindGroup({
      layout: this._bufToTexPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this._bufToTexUniform } },
        { binding: 1, resource: { buffer: buf } },
        { binding: 2, resource: tex.createView() },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this._bufToTexPipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16));
    pass.end();
  }

  renderToCanvas(source, canvas, options = {}) {
    return this._enqueue(async () => {
      if (this._destroyed) throw new Error("Upscaler has been destroyed.");
      if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
      const scale = options.scale ?? this._modelScale;
      const split = options.split ?? 0;
      const srcData = sourceToImageData(source);
      const { width, height } = srcData;
      const outW = width * scale;
      const outH = height * scale;
      const srcBytes = new Uint8Array(srcData.data.buffer, srcData.data.byteOffset, srcData.data.byteLength);
      const plan = this._prepareExecution(srcBytes, width, height, scale, options);

      this._ensurePresentTextures(width, height, outW, outH);
      this.device.queue.writeTexture(
        { texture: this._presentSrcTex },
        srcData.data,
        { bytesPerRow: width * 4, rowsPerImage: height },
        [width, height, 1],
      );

      if (plan) {
        const encoder = this.device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        if (plan.chained) {
          this._encodePassCompute(pass, plan.tiles1.length, plan.srcBuf, plan.midBuf, 0);
          this._encodePassCompute(pass, plan.tiles2.length, plan.midBuf, plan.outBuf, plan.slotAfter1);
        } else {
          this._encodePassCompute(pass, plan.tiles1.length, plan.srcBuf, plan.outBuf, 0);
        }
        pass.end();
        this._encodeBufToTexture(encoder, plan.outBuf, this._presentUpTex, outW, outH);
        this.device.queue.submit([encoder.finish()]);
        options.onProgress?.(1);
      } else {
        const outRgba = await this._upscale(srcBytes, width, height, scale, options);
        this.device.queue.writeTexture(
          { texture: this._presentUpTex },
          outRgba,
          { bytesPerRow: outW * 4, rowsPerImage: outH },
          [outW, outH, 1],
        );
      }

      if (canvas.width !== outW || canvas.height !== outH) {
        canvas.width = outW;
        canvas.height = outH;
      }
      this.presentOnly(canvas, split);
      return { width: outW, height: outH };
    });
  }

  presentOnly(canvas, split = 0) {
    if (!this._presentSrcTex || !this._presentUpTex) return;
    let ctx = this._canvasContexts.get(canvas);
    const format = navigator.gpu.getPreferredCanvasFormat();
    if (!ctx) {
      ctx = canvas.getContext("webgpu");
      ctx.configure({ device: this.device, format, alphaMode: "premultiplied" });
      this._canvasContexts.set(canvas, ctx);
    }
    this.device.queue.writeBuffer(this._presentUniform, 0, new Float32Array([split, 0, 0, 0]));
    const pipeline = this._getPresentPipeline(format);
    const bg = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this._presentUniform } },
        { binding: 1, resource: this._presentSrcTex.createView() },
        { binding: 2, resource: this._presentUpTex.createView() },
        { binding: 3, resource: this._sampler },
      ],
    });
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: ctx.getCurrentTexture().createView(),
          loadOp: "clear",
          storeOp: "store",
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.draw(3);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  _releaseBuffers() {
    if (this._scratch) {
      for (const k of ["skipBuf", "bufA", "bufB", "bufC"]) this._scratch[k].destroy();
      this._scratch = null;
    }
    this._uniformBuf?.destroy();
    this._uniformBuf = null;
    this._uniformCapacitySlots = 0;
    this._uniformStaging = null;
    for (const { buf } of this._bufs.values()) buf.destroy();
    this._bufs.clear();
    for (const buf of this._stripReadbackBufs) buf.destroy();
    this._stripReadbackBufs = [];
    this._stripReadbackBytes = 0;
    this._invalidateBindGroups();
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    this._releaseBuffers();
    this._presentSrcTex?.destroy();
    this._presentUpTex?.destroy();
    this._bufToTexUniform?.destroy();
    for (const buf of this._weightBuffers) buf.destroy();
    this._presentUniform.destroy();
  }
}
