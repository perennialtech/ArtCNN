// SPDX-FileCopyrightText: 2026 perennialtech contributors
// SPDX-License-Identifier: MIT

/**
 * Overlap-tiled WebGPU ArtCNN clean-still RGB upscaler (2x and native/chained 4x).
 * Supports both core f32 and `shader-f16` half-precision pipelines,
 * bilinear and Catmull-Rom skip paths, single-upload zero-crop linear buffers,
 * per-layer shrinking active halos, and single-submit batched on-GPU tile stitching.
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

function sourceDimensions(source) {
  if ("naturalWidth" in source && source.naturalWidth > 0) {
    return { width: source.naturalWidth, height: source.naturalHeight };
  }
  if ("width" in source && "height" in source) {
    return { width: source.width, height: source.height };
  }
  throw new Error("Unsupported image source: missing dimensions.");
}

function sourceToImageData(source) {
  if (source instanceof ImageData) return source;
  const { width, height } = sourceDimensions(source);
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
    const roundBit = 1 << (shift - 1);
    const half = (frac + roundBit - 1 + ((frac >> shift) & 1)) >> shift;
    return sign | half;
  }
  if (exp >= 31) {
    return sign | 0x7c00 | (exp === 143 && frac ? 0x0200 : 0);
  }
  const round = frac + 0x00000fff + ((frac >> 13) & 1);
  return sign | ((exp << 10) + (round >> 13));
}

function packLayerParams(slice, preluSlopes, useF16) {
  if (!preluSlopes) return slice;
  const slopeBytes = useF16 ? preluSlopes.length * 2 : preluSlopes.length * 4;
  const combined = new Uint8Array(slice.byteLength + slopeBytes);
  combined.set(slice, 0);
  if (useF16) {
    const out = new Uint16Array(combined.buffer, slice.byteLength, preluSlopes.length);
    for (let i = 0; i < preluSlopes.length; i++) {
      out[i] = float32ToFloat16Bits(preluSlopes[i]);
    }
  } else {
    const out = new Float32Array(combined.buffer, slice.byteLength, preluSlopes.length);
    out.set(preluSlopes);
  }
  return combined;
}

/**
 * Transform packed dense 3x3 conv weights into linear wave-group Winograd F(2x2, 3x3) layout:
 *   [0 .. cOutV4): biases (vec4)
 *   [cOutV4 .. cOutV4 + 16 * cInV4 * cOutV4 * 4): U[wave][pGroup][z][fk][pi][col0..3] (mat4x4)
 *   [end .. end + cOutV4): optional PReLU slopes (vec4)
 *
 * Each wave's z-loop reads strictly contiguous memory (zero stride jumps across fk or z),
 * maximizing scalar L1 cache utilization on GPU wave64/warp broadcast loads.
 */
function packWinogradF23Params(slice, cInV4, cOutV4, preluSlopes, useF16, pBlk = cOutV4) {
  let src;
  if (useF16) {
    const u16 = new Uint16Array(slice.buffer, slice.byteOffset, slice.byteLength / 2);
    src = float16ToFloat32(u16);
  } else {
    src = new Float32Array(slice.buffer, slice.byteOffset, slice.byteLength / 4);
  }

  const biasFloats = cOutV4 * 4;
  const uFloats = 16 * cInV4 * cOutV4 * 16;
  const slopeFloats = preluSlopes ? biasFloats : 0;
  const totalFloats = biasFloats + uFloats + slopeFloats;
  const f32Out = new Float32Array(totalFloats);

  // Copy biases
  f32Out.set(src.subarray(0, biasFloats), 0);

  // Transform each (p, z, ci, co) 3x3 filter g -> U = G * g * G^T
  // Source layout: biasFloats + (((p * cInV4 + z) * 9 + ky * 3 + kx) * 16 + lane)
  // Dest layout:   biasFloats + (((wave * gz + pGroup) * cInV4 + z) * 4 * pBlk + fk * pBlk + pi) * 16 + lane
  const gz = cOutV4 / pBlk;
  const zStride = 4 * pBlk * 16;
  const wgStride = cInV4 * zStride;
  const fkStride = pBlk * 16;

  for (let p = 0; p < cOutV4; p++) {
    const pGroup = Math.floor(p / pBlk);
    const pi = p - pGroup * pBlk;
    for (let z = 0; z < cInV4; z++) {
      const srcBase = biasFloats + (p * cInV4 + z) * 144;
      const baseW0 = biasFloats + (pGroup * cInV4 + z) * zStride + pi * 16;
      const baseW1 = baseW0 + gz * wgStride;
      const baseW2 = baseW1 + gz * wgStride;
      const baseW3 = baseW2 + gz * wgStride;
      for (let lane = 0; lane < 16; lane++) {
        const g00 = src[srcBase + 0 * 16 + lane];
        const g01 = src[srcBase + 1 * 16 + lane];
        const g02 = src[srcBase + 2 * 16 + lane];
        const g10 = src[srcBase + 3 * 16 + lane];
        const g11 = src[srcBase + 4 * 16 + lane];
        const g12 = src[srcBase + 5 * 16 + lane];
        const g20 = src[srcBase + 6 * 16 + lane];
        const g21 = src[srcBase + 7 * 16 + lane];
        const g22 = src[srcBase + 8 * 16 + lane];

        // T = G * g (4x3)
        const t00 = g00;
        const t01 = g01;
        const t02 = g02;
        const t10 = 0.5 * (g00 + g10 + g20);
        const t11 = 0.5 * (g01 + g11 + g21);
        const t12 = 0.5 * (g02 + g12 + g22);
        const t20 = 0.5 * (g00 - g10 + g20);
        const t21 = 0.5 * (g01 - g11 + g21);
        const t22 = 0.5 * (g02 - g12 + g22);
        const t30 = g20;
        const t31 = g21;
        const t32 = g22;

        // U = T * G^T (4x4), stored contiguously per (wave, pGroup, z, fk, pi)
        const d0 = baseW0 + lane;
        f32Out[d0 + 0 * fkStride] = t00;
        f32Out[d0 + 1 * fkStride] = 0.5 * (t00 + t01 + t02);
        f32Out[d0 + 2 * fkStride] = 0.5 * (t00 - t01 + t02);
        f32Out[d0 + 3 * fkStride] = t02;

        const d1 = baseW1 + lane;
        f32Out[d1 + 0 * fkStride] = t10;
        f32Out[d1 + 1 * fkStride] = 0.5 * (t10 + t11 + t12);
        f32Out[d1 + 2 * fkStride] = 0.5 * (t10 - t11 + t12);
        f32Out[d1 + 3 * fkStride] = t12;

        const d2 = baseW2 + lane;
        f32Out[d2 + 0 * fkStride] = t20;
        f32Out[d2 + 1 * fkStride] = 0.5 * (t20 + t21 + t22);
        f32Out[d2 + 2 * fkStride] = 0.5 * (t20 - t21 + t22);
        f32Out[d2 + 3 * fkStride] = t22;

        const d3 = baseW3 + lane;
        f32Out[d3 + 0 * fkStride] = t30;
        f32Out[d3 + 1 * fkStride] = 0.5 * (t30 + t31 + t32);
        f32Out[d3 + 2 * fkStride] = 0.5 * (t30 - t31 + t32);
        f32Out[d3 + 3 * fkStride] = t32;
      }
    }
  }

  if (preluSlopes) {
    f32Out.set(preluSlopes, biasFloats + uFloats);
  }

  if (!useF16) {
    return new Uint8Array(f32Out.buffer);
  }
  const u16Out = new Uint16Array(totalFloats);
  for (let i = 0; i < totalFloats; i++) {
    u16Out[i] = float32ToFloat16Bits(f32Out[i]);
  }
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
  const makeLayout = (entries) =>
    device.createBindGroupLayout({
      entries: entries.map(([binding, type, hasDynamicOffset = false]) => ({
        binding,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type, hasDynamicOffset },
      })),
    });

  return {
    // binding 0: uniform TileParams (dynamic), 1: ro storage, 2: ro storage, 3: rw storage
    conv4: makeLayout([
      [0, "uniform", true],
      [1, "read-only-storage"],
      [2, "read-only-storage"],
      [3, "storage"],
    ]),
    // binding 0: uniform TileParams (dynamic), 1: ro, 2: ro, 3: rw, 4: ro (residual)
    conv5: makeLayout([
      [0, "uniform", true],
      [1, "read-only-storage"],
      [2, "read-only-storage"],
      [3, "storage"],
      [4, "read-only-storage"],
    ]),
    // binding 0: uniform TileParams (dynamic), 1: ro mixBuf, 2: ro params, 3: ro srcBuf, 4: rw outBuf
    d2s5: makeLayout([
      [0, "uniform", true],
      [1, "read-only-storage"],
      [2, "read-only-storage"],
      [3, "read-only-storage"],
      [4, "storage"],
    ]),
    // binding 0..4 + 5: ro skipBuf (when model has no mix_global layer)
    d2s6: makeLayout([
      [0, "uniform", true],
      [1, "read-only-storage"],
      [2, "read-only-storage"],
      [3, "read-only-storage"],
      [4, "storage"],
      [5, "read-only-storage"],
    ]),
  };
}

const _subgroupIdSupportCache = new WeakMap();

async function supportsSubgroupId(device) {
  let cached = _subgroupIdSupportCache.get(device);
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
  constructor(device, model, pipelines, weightBuffers, layouts, hasMixGlobal, useF16) {
    this.backend = "webgpu";
    this.precision = useF16 ? "f16" : "f32";
    this.device = device;
    this.model = model;
    this._useF16 = useF16;
    this._modelScale = model.manifest.scale || 2;
    this._skipMode = model.manifest.skip_mode || "bilinear";
    this._hasMixGlobal = hasMixGlobal;
    this._pipelines = pipelines;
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

    // Cached GPU buffers (grown lazily, released on destroy)
    this._scratch = null; // { featBytes, skipBuf, bufA, bufB, bufC, midBindGroups }
    this._uniformBuf = null;
    this._uniformCapacitySlots = 0;
    this._uniformStaging = null;
    this._srcBuf = null;
    this._srcBufBytes = 0;
    this._midOutBuf = null;
    this._midOutBufBytes = 0;
    this._outBuf = null;
    this._outBufBytes = 0;
    this._readbackBuf = null;
    this._readbackBufBytes = 0;
    this._stripReadbackBufs = [];
    this._stripReadbackBytes = 0;

    // BindGroup caches for dynamic endpoints (entry binds srcBuf; d2s binds srcBuf + outBuf)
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
    if (!navigator.gpu) {
      throw new Error("WebGPU is not available in this browser.");
    }
    const wantF16 = model.precision === "f16";
    let adapterSubgroupMax = null;
    const device =
      options.device ||
      (await (async () => {
        const adapter = await navigator.gpu.requestAdapter({
          powerPreference: options.powerPreference || "high-performance",
        });
        if (!adapter) {
          throw new Error("No compatible WebGPU adapter found.");
        }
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
    const pLayouts = {
      conv4: device.createPipelineLayout({ bindGroupLayouts: [layouts.conv4] }),
      conv5: device.createPipelineLayout({ bindGroupLayouts: [layouts.conv5] }),
      d2s5: device.createPipelineLayout({ bindGroupLayouts: [layouts.d2s5] }),
      d2s6: device.createPipelineLayout({ bindGroupLayouts: [layouts.d2s6] }),
    };

    const weightBuffers = [];
    const pipelineCache = new Map();
    const layerEntries = [];

    const getOrCompile = (cacheKey, layout, buildCode) => {
      let p = pipelineCache.get(cacheKey);
      if (!p) {
        const module = device.createShaderModule({ code: buildCode() });
        p = device.createComputePipelineAsync({ layout, compute: { module, entryPoint: "main" } });
        pipelineCache.set(cacheKey, p);
      }
      return p;
    };

    for (const layer of manifest.layers) {
      const offset = wantF16 ? layer.byte_offset_f16 : layer.byte_offset;
      const length = wantF16 ? layer.byte_length_f16 : layer.byte_length;
      const slice = rawBytes.subarray(offset, offset + length);
      const hasPrelu = layer.activation === "prelu" && Boolean(layer.prelu_slopes);
      const fuseMixSkip = layer.role === "mix_global";
      let dispatchCfg;
      let packed;
      let entrySpec;

      if (layer.role === "entry") {
        dispatchCfg = { outTileX: WG_X, outTileY: WG_Y, gz: 1, winograd: false };
        packed = packLayerParams(slice, hasPrelu ? layer.prelu_slopes : null, wantF16);
        const key = `in3:${layer.c_out}:${layer.activation}:${hasPrelu}:${manifest.leaky_slope}:${wantF16}`;
        entrySpec = {
          kind: "single",
          pipeline: getOrCompile(key, pLayouts.conv4, () =>
            buildConvIn3Shader({
              cOutV4: layer.c_out / 4,
              activation: layer.activation,
              leakySlope: manifest.leaky_slope,
              preluSlopes: hasPrelu ? layer.prelu_slopes : null,
              useF16: wantF16,
            }),
          ),
        };
      } else if (layer.role === "features_d2s") {
        const cInV4 = layer.c_in / 4;
        const cOutV4 = layer.c_out / 4;
        dispatchCfg = d2sDispatchConfig({
          cInV4,
          scale: modelScale,
          skipMode,
          useF16: wantF16,
          maxWorkgroupStorageBytes: maxWgStorage,
        });
        if (dispatchCfg.winograd) {
          const passPBlk = !wantF16 && cOutV4 === 12 ? 4 : cOutV4;
          packed = packWinogradF23Params(slice, cInV4, cOutV4, null, wantF16, passPBlk);
          const key = `d2sWino23:${layer.c_in}:${modelScale}:${manifest.input_skip}:${skipMode}:${!hasMixGlobal}:${wantF16}:${useSubgroups}:${maxWgStorage >= 32768}`;
          entrySpec = {
            pipeline: getOrCompile(key, hasMixGlobal ? pLayouts.d2s5 : pLayouts.d2s6, () =>
              buildFinalD2SWinogradF23Shader({
                cInV4,
                scale: modelScale,
                inputSkip: manifest.input_skip,
                skipMode,
                fuseSkip: !hasMixGlobal,
                useF16: wantF16,
                useSubgroups,
                maxWorkgroupStorageBytes: maxWgStorage,
              }),
            ),
          };
        } else {
          packed = packLayerParams(slice, null, wantF16);
          const key = `d2s:${layer.c_in}:${modelScale}:${manifest.input_skip}:${skipMode}:${!hasMixGlobal}:${wantF16}`;
          entrySpec = {
            pipeline: getOrCompile(key, hasMixGlobal ? pLayouts.d2s5 : pLayouts.d2s6, () =>
              buildFinalD2SRgbOutShader({
                cInV4,
                scale: modelScale,
                inputSkip: manifest.input_skip,
                skipMode,
                fuseSkip: !hasMixGlobal,
                useF16: wantF16,
              }),
            ),
          };
        }
      } else {
        const cInV4 = layer.c_in / 4;
        const cOutV4 = layer.c_out / 4;
        const resAdd = Boolean(layer.residual_add) || fuseMixSkip;
        dispatchCfg = denseDispatchConfig({ cInV4, cOutV4, useF16: wantF16 });
        if (dispatchCfg.winograd) {
          packed = packWinogradF23Params(slice, cInV4, cOutV4, hasPrelu ? layer.prelu_slopes : null, wantF16, dispatchCfg.pBlk);
          const key = `wino23:${layer.c_in}:${layer.c_out}:${layer.activation}:${hasPrelu}:${manifest.leaky_slope}:${resAdd}:${wantF16}:${useSubgroups}:${maxWgStorage >= 32768}`;
          entrySpec = {
            pipeline: getOrCompile(key, resAdd ? pLayouts.conv5 : pLayouts.conv4, () =>
              buildConvWinogradF23Shader({
                cInV4,
                cOutV4,
                activation: layer.activation,
                leakySlope: manifest.leaky_slope,
                preluSlopes: hasPrelu ? layer.prelu_slopes : null,
                residualAdd: resAdd,
                useF16: wantF16,
                useSubgroups,
                maxWorkgroupStorageBytes: maxWgStorage,
              }),
            ),
          };
        } else {
          packed = packLayerParams(slice, hasPrelu ? layer.prelu_slopes : null, wantF16);
          const key = `dense:${layer.c_in}:${layer.c_out}:${layer.activation}:${hasPrelu}:${manifest.leaky_slope}:${resAdd}:${wantF16}`;
          entrySpec = {
            pipeline: getOrCompile(key, resAdd ? pLayouts.conv5 : pLayouts.conv4, () =>
              buildConvDenseShader({
                cInV4,
                cOutV4,
                activation: layer.activation,
                leakySlope: manifest.leaky_slope,
                preluSlopes: hasPrelu ? layer.prelu_slopes : null,
                residualAdd: resAdd,
                useF16: wantF16,
              }),
            ),
          };
        }
      }

      const buf = device.createBuffer({
        size: packed.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(buf, 0, packed);
      weightBuffers.push(buf);
      layerEntries.push({ dispatch: dispatchCfg, spec: entrySpec });
    }

    const resolvedLayers = await Promise.all(
      layerEntries.map(async ({ dispatch, spec }) => ({
        dispatch,
        pipeline: await spec.pipeline,
      })),
    );

    return new WebGPUUpscaler(
      device,
      model,
      {
        layers: resolvedLayers,
        dispatches: resolvedLayers.map((r) => r.dispatch),
      },
      weightBuffers,
      layouts,
      hasMixGlobal,
      wantF16,
    );
  }

  _ensureUniformBuffer(neededSlots) {
    if (this._uniformBuf && this._uniformCapacitySlots >= neededSlots) {
      return;
    }
    this._uniformBuf?.destroy();
    const cap = Math.max(neededSlots, 64);
    this._uniformBuf = this.device.createBuffer({
      size: cap * this._uniformAlign,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._uniformCapacitySlots = cap;
    this._uniformStaging = new Uint32Array(cap * this._uniformStrideU32);
    // Rebuild bind groups since uniform buffer changed
    this._invalidateBindGroups();
  }

  _invalidateBindGroups() {
    this._entryBindGroup = null;
    this._entryBindKey = null;
    this._d2sBindGroup = null;
    this._d2sBindKey = null;
    if (this._scratch) {
      this._scratch.midBindGroups = null;
    }
  }

  _ensureScratch(maxTilePixels) {
    const filtersV4 = this.model.manifest.filters / 4;
    const vec4Bytes = this._useF16 ? 8 : 16;
    const featBytes = maxTilePixels * filtersV4 * vec4Bytes;

    if (!this._scratch || this._scratch.featBytes < featBytes) {
      if (this._scratch) {
        this._scratch.skipBuf.destroy();
        this._scratch.bufA.destroy();
        this._scratch.bufB.destroy();
        this._scratch.bufC.destroy();
      }
      const device = this.device;
      this._scratch = {
        featBytes,
        skipBuf: device.createBuffer({ size: featBytes, usage: GPUBufferUsage.STORAGE }),
        bufA: device.createBuffer({ size: featBytes, usage: GPUBufferUsage.STORAGE }),
        bufB: device.createBuffer({ size: featBytes, usage: GPUBufferUsage.STORAGE }),
        bufC: device.createBuffer({ size: featBytes, usage: GPUBufferUsage.STORAGE }),
        midBindGroups: null,
        finalInBuf: null,
      };
      this._entryBindGroup = null;
      this._entryBindKey = null;
      this._d2sBindGroup = null;
      this._d2sBindKey = null;
    }

    if (!this._scratch.midBindGroups) {
      const device = this.device;
      const { skipBuf, bufA, bufB, bufC } = this._scratch;
      const layers = this.model.manifest.layers;
      const midBindGroups = new Array(layers.length).fill(null);
      const uniformEntry = { binding: 0, resource: { buffer: this._uniformBuf, offset: 0, size: 48 } };
      let curBuf = skipBuf;
      let resAnchor = skipBuf;

      const makeDenseBg = (idx, inBuf, outBuf, resBuf) => {
        const entries = [
          uniformEntry,
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: this._weightBuffers[idx] } },
          { binding: 3, resource: { buffer: outBuf } },
        ];
        if (resBuf) entries.push({ binding: 4, resource: { buffer: resBuf } });
        return device.createBindGroup({
          layout: resBuf ? this._layouts.conv5 : this._layouts.conv4,
          entries,
        });
      };

      for (let i = 0; i < layers.length; i++) {
        const layer = layers[i];
        if (layer.role === "entry") {
          curBuf = skipBuf;
        } else if (layer.role === "res_conv1") {
          resAnchor = curBuf;
          midBindGroups[i] = makeDenseBg(i, curBuf, bufC, null);
          curBuf = bufC;
        } else if (layer.role === "res_conv2") {
          const nextBuf = resAnchor === bufA ? bufB : bufA;
          midBindGroups[i] = makeDenseBg(i, curBuf, nextBuf, resAnchor);
          curBuf = nextBuf;
        } else if (layer.role === "mix_global") {
          const dstBuf = curBuf === bufA ? bufB : bufA;
          midBindGroups[i] = makeDenseBg(i, curBuf, dstBuf, skipBuf);
          curBuf = dstBuf;
        } else if (layer.role === "features_d2s") {
          this._scratch.finalInBuf = curBuf;
        } else {
          const dstBuf = curBuf === bufA ? bufB : bufA;
          midBindGroups[i] = makeDenseBg(i, curBuf, dstBuf, null);
          curBuf = dstBuf;
        }
      }
      this._scratch.midBindGroups = midBindGroups;
    }

    return this._scratch;
  }

  _getEntryBindGroup(srcBuf) {
    if (this._entryBindGroup && this._entryBindKey === srcBuf) {
      return this._entryBindGroup;
    }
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
    if (!this._hasMixGlobal) {
      entries.push({ binding: 5, resource: { buffer: this._scratch.skipBuf } });
    }
    this._d2sBindGroup = this.device.createBindGroup({
      layout: this._hasMixGlobal ? this._layouts.d2s5 : this._layouts.d2s6,
      entries,
    });
    this._d2sBindKey = { src: srcBuf, out: outBuf };
    return this._d2sBindGroup;
  }

  _ensureStorageBuf(slotName, bytesName, bytes, extraUsage = 0) {
    if (this[slotName] && this[bytesName] >= bytes) {
      return this[slotName];
    }
    this[slotName]?.destroy();
    const buf = this.device.createBuffer({
      size: bytes,
      usage: GPUBufferUsage.STORAGE | extraUsage,
    });
    this[slotName] = buf;
    this[bytesName] = bytes;
    return buf;
  }

  _ensureReadbackBuf(bytes) {
    if (this._readbackBuf && this._readbackBufBytes >= bytes) {
      return this._readbackBuf;
    }
    this._readbackBuf?.destroy();
    this._readbackBuf = this.device.createBuffer({
      size: bytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this._readbackBufBytes = bytes;
    return this._readbackBuf;
  }

  _ensureStripReadbackBufs(count, bytesEach) {
    if (this._stripReadbackBufs.length >= count && this._stripReadbackBytes >= bytesEach) {
      return this._stripReadbackBufs;
    }
    for (const buf of this._stripReadbackBufs) buf.destroy();
    this._stripReadbackBufs = [];
    for (let i = 0; i < count; i++) {
      this._stripReadbackBufs.push(
        this.device.createBuffer({
          size: bytesEach,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        }),
      );
    }
    this._stripReadbackBytes = bytesEach;
    return this._stripReadbackBufs;
  }

  /**
   * Group row-major tiles into contiguous horizontal output strips (each sharing dstY and validH).
   */
  _groupTileStrips(tiles, modelScale, outW, slotBase) {
    const numLayers = this.model.manifest.layers.length;
    const strips = [];
    let cur = null;
    let slot = slotBase;
    for (let i = 0; i < tiles.length; i++) {
      const t = tiles[i];
      if (!cur || cur.dstY !== t.dstY) {
        cur = {
          dstY: t.dstY,
          validH: t.validH,
          byteOff: t.dstY * modelScale * outW * 4,
          byteLen: t.validH * modelScale * outW * 4,
          slotStart: slot,
          tiles: [],
        };
        strips.push(cur);
      }
      cur.tiles.push(t);
      slot += numLayers;
    }
    return strips;
  }

  /**
   * Execute tiles in horizontal strips with a bounded ring of MAP_READ staging buffers so GPU
   * compute, PCIe DMA transfer, and CPU output memcpy overlap across strips.
   */
  async _runPipelinedStrips(strips, srcBuf, outBuf, outByteLen, options, progressOffset, progressSpan, prePassEncoder = null) {
    let maxStripBytes = 0;
    for (let s = 0; s < strips.length; s++) {
      if (strips[s].byteLen > maxStripBytes) maxStripBytes = strips[s].byteLen;
    }
    const ringSize = Math.min(strips.length, 4);
    const ring = this._ensureStripReadbackBufs(ringSize, maxStripBytes);
    const out = new Uint8ClampedArray(outByteLen);
    const inFlight = new Array(ringSize).fill(null);

    const submitStrip = (sIdx, slotIdx, extraPreEncoder = null) => {
      const strip = strips[sIdx];
      const rb = ring[slotIdx];
      const encoder = extraPreEncoder || this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      this._encodePassCompute(pass, strip.tiles, srcBuf, outBuf, strip.slotStart);
      pass.end();
      encoder.copyBufferToBuffer(outBuf, strip.byteOff, rb, 0, strip.byteLen);
      this.device.queue.submit([encoder.finish()]);
      inFlight[slotIdx] = {
        strip,
        rb,
        mapPromise: rb.mapAsync(GPUMapMode.READ, 0, strip.byteLen),
      };
    };

    try {
      for (let s = 0; s < ringSize; s++) {
        submitStrip(s, s, s === 0 ? prePassEncoder : null);
      }
      for (let s = 0; s < strips.length; s++) {
        const slotIdx = s % ringSize;
        const job = inFlight[slotIdx];
        inFlight[slotIdx] = null;
        await job.mapPromise;
        try {
          if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
          const mapped = new Uint8Array(job.rb.getMappedRange(0, job.strip.byteLen));
          out.set(mapped, job.strip.byteOff);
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
      // Ensure any already-queued mapAsync calls settle and unmap so staging buffers stay reusable.
      await Promise.allSettled(
        inFlight.map(async (job) => {
          if (!job) return;
          try {
            await job.mapPromise;
            job.rb.unmap();
          } catch {
            // Buffer may be destroyed or unmapped on error.
          }
        }),
      );
      throw err;
    }
  }

  /**
   * Plan uniform slots and encode all tiles of a single model pass (width x height -> outBuf)
   * into `encoder` starting at `slotBase`. Returns the next free uniform slot index.
   */
  _planPassUniforms(tiles, width, outW, slotBase, uniformData) {
    const numLayers = this.model.manifest.layers.length;
    const stride = this._uniformStrideU32;
    let slot = slotBase;
    for (let ti = 0; ti < tiles.length; ti++) {
      const t = tiles[ti];
      for (let l = 0; l < numLayers; l++) {
        const rem = numLayers - 1 - l;
        const actX = Math.max(0, t.validX - rem);
        const actY = Math.max(0, t.validY - rem);
        const actEndX = Math.min(t.srcW, t.validX + t.validW + rem);
        const actEndY = Math.min(t.srcH, t.validY + t.validH + rem);
        const actW = actEndX - actX;
        const actH = actEndY - actY;

        const base = slot * stride;
        uniformData[base] = t.srcW;
        uniformData[base + 1] = t.srcH;
        uniformData[base + 2] = actX;
        uniformData[base + 3] = actY;
        uniformData[base + 4] = actW;
        uniformData[base + 5] = actH;
        uniformData[base + 6] = t.srcX;
        uniformData[base + 7] = t.srcY;
        uniformData[base + 8] = width;
        uniformData[base + 9] = t.dstX;
        uniformData[base + 10] = t.dstY;
        uniformData[base + 11] = outW;
        slot++;
      }
    }
    return slot;
  }

  _encodePassCompute(pass, tiles, srcBuf, outBuf, slotBase) {
    const layers = this._pipelines.layers;
    const numLayers = layers.length;
    const align = this._uniformAlign;
    const entryBg = this._getEntryBindGroup(srcBuf);
    const midBgs = this._scratch.midBindGroups;
    const d2sBg = this._getD2SBindGroup(srcBuf, outBuf);
    const dynOffset = [0];

    let slot = slotBase;
    for (let ti = 0; ti < tiles.length; ti++) {
      const t = tiles[ti];
      for (let l = 0; l < numLayers; l++) {
        const rem = numLayers - 1 - l;
        const actX = Math.max(0, t.validX - rem);
        const actY = Math.max(0, t.validY - rem);
        const actW = Math.min(t.srcW, t.validX + t.validW + rem) - actX;
        const actH = Math.min(t.srcH, t.validY + t.validH + rem) - actY;
        const entry = layers[l];
        const d = entry.dispatch;
        const bg = l === 0 ? entryBg : l === numLayers - 1 ? d2sBg : midBgs[l];
        dynOffset[0] = slot * align;
        const parX = d.winograd ? (t.srcX + actX) & 1 : 0;
        const parY = d.winograd ? (t.srcY + actY) & 1 : 0;
        pass.setPipeline(entry.pipeline);
        pass.setBindGroup(0, bg, dynOffset);
        pass.dispatchWorkgroups(Math.ceil((actW + parX) / d.outTileX), Math.ceil((actH + parY) / d.outTileY), d.gz);
        slot++;
      }
    }
    return slot;
  }

  async _runSingleTileReadback(tileRgba, width, height) {
    const modelScale = this._modelScale;
    const outW = width * modelScale;
    const outH = height * modelScale;
    const srcBytes = width * height * 4;
    const outBytes = outW * outH * 4;
    const numLayers = this.model.manifest.layers.length;

    const tile = {
      srcX: 0,
      srcY: 0,
      srcW: width,
      srcH: height,
      validX: 0,
      validY: 0,
      validW: width,
      validH: height,
      dstX: 0,
      dstY: 0,
    };

    this._ensureUniformBuffer(numLayers);
    this._ensureScratch(width * height);
    const srcBuf = this._ensureStorageBuf("_srcBuf", "_srcBufBytes", srcBytes, GPUBufferUsage.COPY_DST);
    const outBuf = this._ensureStorageBuf("_outBuf", "_outBufBytes", outBytes, GPUBufferUsage.COPY_SRC);
    const readbackBuf = this._ensureReadbackBuf(outBytes);

    this._planPassUniforms([tile], width, outW, 0, this._uniformStaging);
    this.device.queue.writeBuffer(
      this._uniformBuf,
      0,
      this._uniformStaging.buffer,
      0,
      numLayers * this._uniformAlign,
    );
    this.device.queue.writeBuffer(srcBuf, 0, tileRgba.buffer, tileRgba.byteOffset, srcBytes);

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    this._encodePassCompute(pass, [tile], srcBuf, outBuf, 0);
    pass.end();
    encoder.copyBufferToBuffer(outBuf, 0, readbackBuf, 0, outBytes);
    this.device.queue.submit([encoder.finish()]);

    await readbackBuf.mapAsync(GPUMapMode.READ, 0, outBytes);
    try {
      return new Uint8ClampedArray(readbackBuf.getMappedRange(0, outBytes).slice(0));
    } finally {
      readbackBuf.unmap();
    }
  }

  async _upscaleSinglePass(srcBytes, width, height, options = {}, progressOffset = 0, progressSpan = 1) {
    if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
    const modelScale = this._modelScale;
    const tileSize = options.tileSize ?? 256;
    const defaultOverlap = Math.max(2, this.model.manifest.receptive_radius || 8);
    const overlap = options.overlap ?? defaultOverlap;
    const tiles = planTiles(width, height, tileSize, overlap);

    const outW = width * modelScale;
    const outH = height * modelScale;
    const inByteLen = width * height * 4;
    const outByteLen = outW * outH * 4;
    const maxStorage = this.device.limits.maxStorageBufferBindingSize;

    // Fast batched single-upload, single-submit, zero-crop on-GPU linear stitched path.
    if (inByteLen <= maxStorage && outByteLen <= maxStorage) {
      let maxTilePixels = 0;
      for (let i = 0; i < tiles.length; i++) {
        const px = tiles[i].srcW * tiles[i].srcH;
        if (px > maxTilePixels) maxTilePixels = px;
      }
      const numLayers = this.model.manifest.layers.length;
      const totalSlots = tiles.length * numLayers;

      this._ensureUniformBuffer(totalSlots);
      this._ensureScratch(maxTilePixels);
      const srcBuf = this._ensureStorageBuf("_srcBuf", "_srcBufBytes", inByteLen, GPUBufferUsage.COPY_DST);
      const outBuf = this._ensureStorageBuf("_outBuf", "_outBufBytes", outByteLen, GPUBufferUsage.COPY_SRC);

      this._planPassUniforms(tiles, width, outW, 0, this._uniformStaging);
      this.device.queue.writeBuffer(
        this._uniformBuf,
        0,
        this._uniformStaging.buffer,
        0,
        totalSlots * this._uniformAlign,
      );
      this.device.queue.writeBuffer(srcBuf, 0, srcBytes.buffer, srcBytes.byteOffset, inByteLen);

      const strips = this._groupTileStrips(tiles, modelScale, outW, 0);
      if (strips.length >= 2) {
        return this._runPipelinedStrips(strips, srcBuf, outBuf, outByteLen, options, progressOffset, progressSpan);
      }

      const readbackBuf = this._ensureReadbackBuf(outByteLen);
      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      this._encodePassCompute(pass, tiles, srcBuf, outBuf, 0);
      pass.end();
      encoder.copyBufferToBuffer(outBuf, 0, readbackBuf, 0, outByteLen);
      this.device.queue.submit([encoder.finish()]);

      options.onProgress?.(progressOffset + 0.5 * progressSpan);
      await readbackBuf.mapAsync(GPUMapMode.READ, 0, outByteLen);
      let out;
      try {
        out = new Uint8ClampedArray(readbackBuf.getMappedRange(0, outByteLen).slice(0));
      } finally {
        readbackBuf.unmap();
      }
      options.onProgress?.(progressOffset + progressSpan);
      return out;
    }

    // Fallback path for ultra-large outputs exceeding maxStorageBufferBindingSize.
    const out = new Uint8ClampedArray(outByteLen);
    for (let i = 0; i < tiles.length; i++) {
      if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
      const t = tiles[i];
      const crop = cropRgba(srcBytes, width, t.srcX, t.srcY, t.srcW, t.srcH);
      const tileOut = await this._runSingleTileReadback(crop, t.srcW, t.srcH);
      const tOutW = t.srcW * modelScale;
      const vx = t.validX * modelScale;
      const vy = t.validY * modelScale;
      const vw = t.validW * modelScale;
      const vh = t.validH * modelScale;
      const dx = t.dstX * modelScale;
      const dy = t.dstY * modelScale;
      for (let y = 0; y < vh; y++) {
        const srcOff = ((vy + y) * tOutW + vx) * 4;
        const dstOff = ((dy + y) * outW + dx) * 4;
        out.set(tileOut.subarray(srcOff, srcOff + vw * 4), dstOff);
      }
      options.onProgress?.(progressOffset + ((i + 1) / tiles.length) * progressSpan);
    }
    return out;
  }

  async _upscaleChained4x(srcBytes, width, height, options = {}) {
    if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
    const tileSize = options.tileSize ?? 256;
    const defaultOverlap = Math.max(2, this.model.manifest.receptive_radius || 8);
    const overlap = options.overlap ?? defaultOverlap;
    const midW = width * 2;
    const midH = height * 2;
    const outW = width * 4;
    const outH = height * 4;
    const inBytes = width * height * 4;
    const midBytes = midW * midH * 4;
    const outBytes = outW * outH * 4;
    const maxStorage = this.device.limits.maxStorageBufferBindingSize;

    // Keep intermediate 2x result on GPU in a single submission when buffers fit.
    if (inBytes <= maxStorage && midBytes <= maxStorage && outBytes <= maxStorage) {
      const tiles1 = planTiles(width, height, tileSize, overlap);
      const tiles2 = planTiles(midW, midH, tileSize, overlap);
      let maxTilePixels = 0;
      for (const t of tiles1) maxTilePixels = Math.max(maxTilePixels, t.srcW * t.srcH);
      for (const t of tiles2) maxTilePixels = Math.max(maxTilePixels, t.srcW * t.srcH);

      const numLayers = this.model.manifest.layers.length;
      const totalSlots = (tiles1.length + tiles2.length) * numLayers;

      this._ensureUniformBuffer(totalSlots);
      this._ensureScratch(maxTilePixels);
      const srcBuf = this._ensureStorageBuf("_srcBuf", "_srcBufBytes", inBytes, GPUBufferUsage.COPY_DST);
      const midBuf = this._ensureStorageBuf("_midOutBuf", "_midOutBufBytes", midBytes);
      const outBuf = this._ensureStorageBuf("_outBuf", "_outBufBytes", outBytes, GPUBufferUsage.COPY_SRC);

      const slotAfter1 = this._planPassUniforms(tiles1, width, midW, 0, this._uniformStaging);
      this._planPassUniforms(tiles2, midW, outW, slotAfter1, this._uniformStaging);

      this.device.queue.writeBuffer(
        this._uniformBuf,
        0,
        this._uniformStaging.buffer,
        0,
        totalSlots * this._uniformAlign,
      );
      this.device.queue.writeBuffer(srcBuf, 0, srcBytes.buffer, srcBytes.byteOffset, inBytes);

      const strips2 = this._groupTileStrips(tiles2, 2, outW, slotAfter1);
      if (strips2.length >= 2) {
        const preEnc = this.device.createCommandEncoder();
        const pass1 = preEnc.beginComputePass();
        this._encodePassCompute(pass1, tiles1, srcBuf, midBuf, 0);
        pass1.end();
        return this._runPipelinedStrips(strips2, midBuf, outBuf, outBytes, options, 0.25, 0.75, preEnc);
      }

      const readbackBuf = this._ensureReadbackBuf(outBytes);
      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      this._encodePassCompute(pass, tiles1, srcBuf, midBuf, 0);
      this._encodePassCompute(pass, tiles2, midBuf, outBuf, slotAfter1);
      pass.end();
      encoder.copyBufferToBuffer(outBuf, 0, readbackBuf, 0, outBytes);
      this.device.queue.submit([encoder.finish()]);

      options.onProgress?.(0.5);
      await readbackBuf.mapAsync(GPUMapMode.READ, 0, outBytes);
      let out;
      try {
        out = new Uint8ClampedArray(readbackBuf.getMappedRange(0, outBytes).slice(0));
      } finally {
        readbackBuf.unmap();
      }
      options.onProgress?.(1);
      return out;
    }

    const mid = await this._upscaleSinglePass(srcBytes, width, height, options, 0, 0.25);
    return this._upscaleSinglePass(mid, midW, midH, options, 0.25, 0.75);
  }

  upscaleRgba(rgba, width, height, options = {}) {
    const run = async () => {
      if (this._destroyed) throw new Error("Upscaler has been destroyed.");
      const modelScale = this._modelScale;
      const scale = options.scale ?? modelScale;
      const srcBytes = rgba instanceof Uint8Array ? rgba : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
      if (scale === modelScale) {
        return this._upscaleSinglePass(srcBytes, width, height, options, 0, 1);
      }
      if (modelScale === 2 && scale === 4) {
        return this._upscaleChained4x(srcBytes, width, height, options);
      }
      throw new Error(`Unsupported scale: ${scale} for ${modelScale}x model.`);
    };
    const next = this._queue.then(run, run);
    this._queue = next.catch(() => {});
    return next;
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
        fragment: {
          module: this._presentModule,
          entryPoint: "fsMain",
          targets: [{ format }],
        },
        primitive: { topology: "triangle-list" },
      });
      this._presentPipelines.set(format, pipeline);
    }
    return pipeline;
  }

  _ensurePresentTextures(srcW, srcH, outW, outH) {
    if (
      !this._presentSrcTex ||
      !this._presentUpTex ||
      this._presentW !== outW ||
      this._presentH !== outH ||
      this._presentSrcTex.width !== srcW ||
      this._presentSrcTex.height !== srcH
    ) {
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
  }

  _uploadPresentPair(srcData, upData) {
    const outW = upData.width;
    const outH = upData.height;
    this._ensurePresentTextures(srcData.width, srcData.height, outW, outH);
    this.device.queue.writeTexture(
      { texture: this._presentSrcTex },
      srcData.data,
      { bytesPerRow: srcData.width * 4, rowsPerImage: srcData.height },
      [srcData.width, srcData.height, 1],
    );
    this.device.queue.writeTexture(
      { texture: this._presentUpTex },
      upData.data,
      { bytesPerRow: outW * 4, rowsPerImage: outH },
      [outW, outH, 1],
    );
  }

  _encodeBufToTexture(encoder, buf, tex, width, height) {
    const bytesPerRow = width * 4;
    if ((bytesPerRow & 255) === 0) {
      encoder.copyBufferToTexture(
        { buffer: buf, offset: 0, bytesPerRow, rowsPerImage: height },
        { texture: tex },
        [width, height, 1],
      );
      return;
    }
    if (!this._bufToTexPipeline) {
      const mod = this.device.createShaderModule({ code: buildBufferToTextureShader() });
      this._bufToTexPipeline = this.device.createComputePipeline({
        layout: "auto",
        compute: { module: mod, entryPoint: "main" },
      });
      this._bufToTexUniform = this.device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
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

  async renderToCanvas(source, canvas, options = {}) {
    const run = async () => {
      if (this._destroyed) throw new Error("Upscaler has been destroyed.");
      const modelScale = this._modelScale;
      const scale = options.scale ?? modelScale;
      if (scale !== modelScale && !(modelScale === 2 && scale === 4)) {
        throw new Error(`Unsupported scale: ${scale} for ${modelScale}x model.`);
      }
      const split = options.split ?? 0;
      const srcData = sourceToImageData(source);
      const { width, height } = srcData;
      const outW = width * scale;
      const outH = height * scale;
      const inBytes = width * height * 4;
      const outBytes = outW * outH * 4;
      const maxStorage = this.device.limits.maxStorageBufferBindingSize;
      const canZeroReadback =
        (scale === modelScale || (modelScale === 2 && scale === 4)) &&
        inBytes <= maxStorage &&
        outBytes <= maxStorage &&
        (scale === modelScale || width * 2 * height * 2 * 4 <= maxStorage);

      if (canZeroReadback) {
        if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
        const tileSize = options.tileSize ?? 256;
        const defaultOverlap = Math.max(2, this.model.manifest.receptive_radius || 8);
        const overlap = options.overlap ?? defaultOverlap;
        const numLayers = this.model.manifest.layers.length;
        const srcBytes = new Uint8Array(srcData.data.buffer, srcData.data.byteOffset, srcData.data.byteLength);

        this._ensurePresentTextures(width, height, outW, outH);
        this.device.queue.writeTexture(
          { texture: this._presentSrcTex },
          srcData.data,
          { bytesPerRow: width * 4, rowsPerImage: height },
          [width, height, 1],
        );

        const encoder = this.device.createCommandEncoder();
        if (scale === modelScale) {
          const tiles = planTiles(width, height, tileSize, overlap);
          let maxTilePixels = 0;
          for (const t of tiles) maxTilePixels = Math.max(maxTilePixels, t.srcW * t.srcH);
          const totalSlots = tiles.length * numLayers;
          this._ensureUniformBuffer(totalSlots);
          this._ensureScratch(maxTilePixels);
          const srcBuf = this._ensureStorageBuf("_srcBuf", "_srcBufBytes", inBytes, GPUBufferUsage.COPY_DST);
          const outBuf = this._ensureStorageBuf("_outBuf", "_outBufBytes", outBytes, GPUBufferUsage.COPY_SRC);
          this._planPassUniforms(tiles, width, outW, 0, this._uniformStaging);
          this.device.queue.writeBuffer(this._uniformBuf, 0, this._uniformStaging.buffer, 0, totalSlots * this._uniformAlign);
          this.device.queue.writeBuffer(srcBuf, 0, srcBytes.buffer, srcBytes.byteOffset, inBytes);
          const pass = encoder.beginComputePass();
          this._encodePassCompute(pass, tiles, srcBuf, outBuf, 0);
          pass.end();
          this._encodeBufToTexture(encoder, outBuf, this._presentUpTex, outW, outH);
        } else {
          const midW = width * 2;
          const midH = height * 2;
          const midBytes = midW * midH * 4;
          const tiles1 = planTiles(width, height, tileSize, overlap);
          const tiles2 = planTiles(midW, midH, tileSize, overlap);
          let maxTilePixels = 0;
          for (const t of tiles1) maxTilePixels = Math.max(maxTilePixels, t.srcW * t.srcH);
          for (const t of tiles2) maxTilePixels = Math.max(maxTilePixels, t.srcW * t.srcH);
          const totalSlots = (tiles1.length + tiles2.length) * numLayers;
          this._ensureUniformBuffer(totalSlots);
          this._ensureScratch(maxTilePixels);
          const srcBuf = this._ensureStorageBuf("_srcBuf", "_srcBufBytes", inBytes, GPUBufferUsage.COPY_DST);
          const midBuf = this._ensureStorageBuf("_midOutBuf", "_midOutBufBytes", midBytes);
          const outBuf = this._ensureStorageBuf("_outBuf", "_outBufBytes", outBytes, GPUBufferUsage.COPY_SRC);
          const slotAfter1 = this._planPassUniforms(tiles1, width, midW, 0, this._uniformStaging);
          this._planPassUniforms(tiles2, midW, outW, slotAfter1, this._uniformStaging);
          this.device.queue.writeBuffer(this._uniformBuf, 0, this._uniformStaging.buffer, 0, totalSlots * this._uniformAlign);
          this.device.queue.writeBuffer(srcBuf, 0, srcBytes.buffer, srcBytes.byteOffset, inBytes);
          const pass = encoder.beginComputePass();
          this._encodePassCompute(pass, tiles1, srcBuf, midBuf, 0);
          this._encodePassCompute(pass, tiles2, midBuf, outBuf, slotAfter1);
          pass.end();
          this._encodeBufToTexture(encoder, outBuf, this._presentUpTex, outW, outH);
        }

        this.device.queue.submit([encoder.finish()]);
        if (canvas.width !== outW || canvas.height !== outH) {
          canvas.width = outW;
          canvas.height = outH;
        }
        this.presentOnly(canvas, split);
        options.onProgress?.(1);
        return { width: outW, height: outH };
      }

      const srcBytes = new Uint8Array(srcData.data.buffer, srcData.data.byteOffset, srcData.data.byteLength);
      const outRgba =
        scale === modelScale
          ? await this._upscaleSinglePass(srcBytes, width, height, options, 0, 1)
          : await this._upscaleChained4x(srcBytes, width, height, options);
      const upData = new ImageData(outRgba, outW, outH);
      this._uploadPresentPair(srcData, upData);

      if (canvas.width !== upData.width || canvas.height !== upData.height) {
        canvas.width = upData.width;
        canvas.height = upData.height;
      }
      this.presentOnly(canvas, split);
      return { width: upData.width, height: upData.height };
    };
    const next = this._queue.then(run, run);
    this._queue = next.catch(() => {});
    return next;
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
      this._scratch.skipBuf.destroy();
      this._scratch.bufA.destroy();
      this._scratch.bufB.destroy();
      this._scratch.bufC.destroy();
      this._scratch = null;
    }
    this._uniformBuf?.destroy();
    this._uniformBuf = null;
    this._uniformCapacitySlots = 0;
    this._uniformStaging = null;
    this._srcBuf?.destroy();
    this._srcBuf = null;
    this._srcBufBytes = 0;
    this._midOutBuf?.destroy();
    this._midOutBuf = null;
    this._midOutBufBytes = 0;
    this._outBuf?.destroy();
    this._outBuf = null;
    this._outBufBytes = 0;
    this._readbackBuf?.destroy();
    this._readbackBuf = null;
    this._readbackBufBytes = 0;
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
