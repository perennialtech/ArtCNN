// SPDX-FileCopyrightText: 2026 perennialtech contributors
// SPDX-License-Identifier: MIT

/**
 * Overlap-tiled WebGPU ArtCNN clean-still RGB upscaler (2x and native/chained 4x).
 * Supports both core f32 and `shader-f16` half-precision pipelines,
 * bilinear and Catmull-Rom skip paths, and pipelined on-GPU tile stitching.
 */

import {
  WG_X,
  WG_Y,
  buildConvDenseShader,
  buildConvIn3Shader,
  buildFinalD2SRgbOutShader,
  buildPresentShader,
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
    return sign | 0x7c00 | (frac ? 0x0200 : 0);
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

function cropRgba(rgba, width, sx, sy, sw, sh) {
  const out = new Uint8Array(sw * sh * 4);
  for (let y = 0; y < sh; y++) {
    const srcOff = ((sy + y) * width + sx) * 4;
    out.set(rgba.subarray(srcOff, srcOff + sw * 4), y * sw * 4);
  }
  return out;
}

function destroyTileEntry(entry) {
  entry.srcTex.destroy();
  entry.outTex.destroy();
  entry.readbackBuf?.destroy();
  entry.skipBuf.destroy();
  entry.bufA.destroy();
  entry.bufB.destroy();
  entry.bufC.destroy();
}

export class WebGPUUpscaler {
  constructor(device, model, pipelines, weightBuffers, useF16) {
    this.backend = "webgpu";
    this.precision = useF16 ? "f16" : "f32";
    this.device = device;
    this.model = model;
    this._useF16 = useF16;
    this._modelScale = model.manifest.scale || 2;
    this._skipMode = model.manifest.skip_mode || "bilinear";
    this._pipelines = pipelines;
    this._weightBuffers = weightBuffers;
    this._sampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });
    this._dimsBuffer = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._presentUniform = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._presentModule = device.createShaderModule({ code: buildPresentShader() });
    this._presentPipelines = new Map();
    this._canvasContexts = new WeakMap();
    this._tileCache = new Map();
    this._stitchCache = null;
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
        const desc = {};
        if (wantF16) desc.requiredFeatures = ["shader-f16"];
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

    const { manifest, weights } = model;
    const modelScale = manifest.scale || 2;
    const skipMode = manifest.skip_mode || "bilinear";
    const rawBytes = new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength);
    const hasMixGlobal = manifest.layers.some((layer) => layer.role === "mix_global");
    const weightBuffers = [];
    const pipelineCache = new Map();
    const pipelinePromises = [];

    for (const layer of manifest.layers) {
      const offset = wantF16 ? layer.byte_offset_f16 : layer.byte_offset;
      const length = wantF16 ? layer.byte_length_f16 : layer.byte_length;
      const slice = rawBytes.subarray(offset, offset + length);
      const hasPrelu = layer.activation === "prelu" && Boolean(layer.prelu_slopes);
      const packed = packLayerParams(slice, hasPrelu ? layer.prelu_slopes : null, wantF16);
      const buf = device.createBuffer({
        size: packed.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(buf, 0, packed);
      weightBuffers.push(buf);

      const fuseMixSkip = layer.role === "mix_global";
      let cacheKey;
      let buildCode;
      if (layer.role === "entry") {
        cacheKey = `in3:${layer.c_out}:${layer.activation}:${hasPrelu}:${manifest.leaky_slope}:${wantF16}`;
        buildCode = () =>
          buildConvIn3Shader({
            cOutV4: layer.c_out / 4,
            activation: layer.activation,
            leakySlope: manifest.leaky_slope,
            preluSlopes: hasPrelu ? layer.prelu_slopes : null,
            useF16: wantF16,
          });
      } else if (layer.role === "features_d2s") {
        cacheKey = `d2s:${layer.c_in}:${modelScale}:${manifest.input_skip}:${skipMode}:${!hasMixGlobal}:${wantF16}`;
        buildCode = () =>
          buildFinalD2SRgbOutShader({
            cInV4: layer.c_in / 4,
            scale: modelScale,
            inputSkip: manifest.input_skip,
            skipMode,
            fuseSkip: !hasMixGlobal,
            useF16: wantF16,
          });
      } else {
        const resAdd = Boolean(layer.residual_add) || fuseMixSkip;
        cacheKey = `dense:${layer.c_in}:${layer.c_out}:${layer.activation}:${hasPrelu}:${manifest.leaky_slope}:${resAdd}:${wantF16}`;
        buildCode = () =>
          buildConvDenseShader({
            cInV4: layer.c_in / 4,
            cOutV4: layer.c_out / 4,
            activation: layer.activation,
            leakySlope: manifest.leaky_slope,
            preluSlopes: hasPrelu ? layer.prelu_slopes : null,
            residualAdd: resAdd,
            useF16: wantF16,
          });
      }

      let pPromise = pipelineCache.get(cacheKey);
      if (!pPromise) {
        const module = device.createShaderModule({ code: buildCode() });
        pPromise = device.createComputePipelineAsync({
          layout: "auto",
          compute: { module, entryPoint: "main" },
        });
        pipelineCache.set(cacheKey, pPromise);
      }
      pipelinePromises.push(pPromise);
    }

    const layerPipelines = await Promise.all(pipelinePromises);
    return new WebGPUUpscaler(device, model, { layers: layerPipelines }, weightBuffers, wantF16);
  }

  _getTileResources(width, height) {
    const key = `${width}x${height}`;
    const existing = this._tileCache.get(key);
    if (existing) {
      return existing;
    }

    const device = this.device;
    const modelScale = this._modelScale;
    const filtersV4 = this.model.manifest.filters / 4;
    const vec4Bytes = this._useF16 ? 8 : 16;
    const featBytes = width * height * filtersV4 * vec4Bytes;

    const srcTex = device.createTexture({
      size: [width, height, 1],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const outTex = device.createTexture({
      size: [width * modelScale, height * modelScale, 1],
      format: "rgba8unorm",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });

    const skipBuf = device.createBuffer({ size: featBytes, usage: GPUBufferUsage.STORAGE });
    const bufA = device.createBuffer({ size: featBytes, usage: GPUBufferUsage.STORAGE });
    const bufB = device.createBuffer({ size: featBytes, usage: GPUBufferUsage.STORAGE });
    const bufC = device.createBuffer({ size: featBytes, usage: GPUBufferUsage.STORAGE });

    const layerBindGroups = [];
    const layers = this.model.manifest.layers;
    let curBuf = skipBuf;
    let resAnchor = skipBuf;

    for (let i = 0; i < layers.length; i++) {
      const layer = layers[i];
      const pipeline = this._pipelines.layers[i];
      if (layer.role === "entry") {
        layerBindGroups.push(
          device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this._dimsBuffer } },
              { binding: 1, resource: srcTex.createView() },
              { binding: 2, resource: { buffer: this._weightBuffers[i] } },
              { binding: 3, resource: { buffer: skipBuf } },
            ],
          }),
        );
        curBuf = skipBuf;
      } else if (layer.role === "res_conv1") {
        resAnchor = curBuf;
        layerBindGroups.push(
          device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this._dimsBuffer } },
              { binding: 1, resource: { buffer: curBuf } },
              { binding: 2, resource: { buffer: this._weightBuffers[i] } },
              { binding: 3, resource: { buffer: bufC } },
            ],
          }),
        );
        curBuf = bufC;
      } else if (layer.role === "res_conv2") {
        const nextBuf = resAnchor === bufA ? bufB : bufA;
        layerBindGroups.push(
          device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this._dimsBuffer } },
              { binding: 1, resource: { buffer: curBuf } },
              { binding: 2, resource: { buffer: this._weightBuffers[i] } },
              { binding: 3, resource: { buffer: nextBuf } },
              { binding: 4, resource: { buffer: resAnchor } },
            ],
          }),
        );
        curBuf = nextBuf;
      } else if (layer.role === "mix_global") {
        const dstBuf = curBuf === bufA ? bufB : bufA;
        layerBindGroups.push(
          device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this._dimsBuffer } },
              { binding: 1, resource: { buffer: curBuf } },
              { binding: 2, resource: { buffer: this._weightBuffers[i] } },
              { binding: 3, resource: { buffer: dstBuf } },
              { binding: 4, resource: { buffer: skipBuf } },
            ],
          }),
        );
        curBuf = dstBuf;
      } else if (layer.role === "features_d2s") {
        const hasMixGlobal = layers.some((l) => l.role === "mix_global");
        const entries = [
          { binding: 0, resource: { buffer: this._dimsBuffer } },
          { binding: 1, resource: { buffer: curBuf } },
          { binding: 3, resource: { buffer: this._weightBuffers[i] } },
          { binding: 4, resource: srcTex.createView() },
          { binding: 6, resource: outTex.createView() },
        ];
        if (!hasMixGlobal) {
          entries.push({ binding: 2, resource: { buffer: skipBuf } });
        }
        layerBindGroups.push(
          device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries,
          }),
        );
      } else {
        const dstBuf = curBuf === bufA ? bufB : bufA;
        layerBindGroups.push(
          device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this._dimsBuffer } },
              { binding: 1, resource: { buffer: curBuf } },
              { binding: 2, resource: { buffer: this._weightBuffers[i] } },
              { binding: 3, resource: { buffer: dstBuf } },
            ],
          }),
        );
        curBuf = dstBuf;
      }
    }

    const entry = {
      width,
      height,
      srcTex,
      outTex,
      readbackBuf: null,
      bytesPerRow: Math.ceil((width * modelScale * 4) / 256) * 256,
      skipBuf,
      bufA,
      bufB,
      bufC,
      layerBindGroups,
    };

    // Keep cache bounded (at most 4 unique tile shapes per grid).
    if (this._tileCache.size >= 8) {
      const oldestKey = this._tileCache.keys().next().value;
      destroyTileEntry(this._tileCache.get(oldestKey));
      this._tileCache.delete(oldestKey);
    }
    this._tileCache.set(key, entry);
    return entry;
  }

  _encodeTileCompute(encoder, tileRes, width, height) {
    const pass = encoder.beginComputePass();
    const gx = Math.ceil(width / WG_X);
    const gy = Math.ceil(height / WG_Y);
    const layers = this._pipelines.layers;
    const bindGroups = tileRes.layerBindGroups;
    for (let i = 0; i < layers.length; i++) {
      pass.setPipeline(layers[i]);
      pass.setBindGroup(0, bindGroups[i]);
      pass.dispatchWorkgroups(gx, gy);
    }
    pass.end();
  }

  async _runTileReadback(tileRgba, width, height) {
    const modelScale = this._modelScale;
    const outW = width * modelScale;
    const outH = height * modelScale;
    const tileRes = this._getTileResources(width, height);

    if (!tileRes.readbackBuf) {
      tileRes.readbackBuf = this.device.createBuffer({
        size: tileRes.bytesPerRow * outH,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }

    this.device.queue.writeBuffer(this._dimsBuffer, 0, new Uint32Array([width, height, 0, 0]));
    this.device.queue.writeTexture(
      { texture: tileRes.srcTex },
      tileRgba,
      { bytesPerRow: width * 4, rowsPerImage: height },
      [width, height, 1],
    );

    const encoder = this.device.createCommandEncoder();
    this._encodeTileCompute(encoder, tileRes, width, height);
    encoder.copyTextureToBuffer(
      { texture: tileRes.outTex },
      { buffer: tileRes.readbackBuf, bytesPerRow: tileRes.bytesPerRow, rowsPerImage: outH },
      [outW, outH, 1],
    );
    this.device.queue.submit([encoder.finish()]);

    await tileRes.readbackBuf.mapAsync(GPUMapMode.READ);
    const mapped = new Uint8Array(tileRes.readbackBuf.getMappedRange());
    const out = new Uint8ClampedArray(outW * outH * 4);
    if (tileRes.bytesPerRow === outW * 4) {
      out.set(mapped.subarray(0, outW * outH * 4));
    } else {
      for (let y = 0; y < outH; y++) {
        const srcOff = y * tileRes.bytesPerRow;
        out.set(mapped.subarray(srcOff, srcOff + outW * 4), y * outW * 4);
      }
    }
    tileRes.readbackBuf.unmap();
    return out;
  }

  async _upscaleTiled(rgba, width, height, options = {}, progressOffset = 0, progressSpan = 1) {
    const modelScale = this._modelScale;
    const tileSize = options.tileSize ?? 256;
    const defaultOverlap = Math.max(16, (this.model.manifest.receptive_radius || 8) + 2);
    const overlap = options.overlap ?? defaultOverlap;
    const tiles = planTiles(width, height, tileSize, overlap);

    if (tiles.length === 1) {
      const out = await this._runTileReadback(rgba, width, height);
      options.onProgress?.(progressOffset + progressSpan);
      return out;
    }

    const outW = width * modelScale;
    const outH = height * modelScale;
    const maxDim = this.device.limits.maxTextureDimension2D;

    // Fast pipelined path: stitch all tiles on GPU into a cached output texture and do ONE readback.
    if (outW <= maxDim && outH <= maxDim) {
      if (!this._stitchCache || this._stitchCache.width !== outW || this._stitchCache.height !== outH) {
        this._stitchCache?.outTex.destroy();
        this._stitchCache?.readbackBuf.destroy();
        const bytesPerRow = Math.ceil((outW * 4) / 256) * 256;
        this._stitchCache = {
          width: outW,
          height: outH,
          bytesPerRow,
          outTex: this.device.createTexture({
            size: [outW, outH, 1],
            format: "rgba8unorm",
            usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
          }),
          readbackBuf: this.device.createBuffer({
            size: bytesPerRow * outH,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          }),
        };
      }
      const { outTex: fullOutTex, readbackBuf: fullReadbackBuf, bytesPerRow: fullBytesPerRow } = this._stitchCache;

      for (let i = 0; i < tiles.length; i++) {
        if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
        const t = tiles[i];
        const crop = cropRgba(rgba, width, t.srcX, t.srcY, t.srcW, t.srcH);
        const tileRes = this._getTileResources(t.srcW, t.srcH);

        this.device.queue.writeBuffer(this._dimsBuffer, 0, new Uint32Array([t.srcW, t.srcH, 0, 0]));
        this.device.queue.writeTexture(
          { texture: tileRes.srcTex },
          crop,
          { bytesPerRow: t.srcW * 4, rowsPerImage: t.srcH },
          [t.srcW, t.srcH, 1],
        );

        const encoder = this.device.createCommandEncoder();
        this._encodeTileCompute(encoder, tileRes, t.srcW, t.srcH);
        encoder.copyTextureToTexture(
          { texture: tileRes.outTex, origin: [t.validX * modelScale, t.validY * modelScale, 0] },
          { texture: fullOutTex, origin: [t.dstX * modelScale, t.dstY * modelScale, 0] },
          [t.validW * modelScale, t.validH * modelScale, 1],
        );
        this.device.queue.submit([encoder.finish()]);
        options.onProgress?.(progressOffset + ((i + 1) / (tiles.length + 1)) * progressSpan);
      }

      const finalEncoder = this.device.createCommandEncoder();
      finalEncoder.copyTextureToBuffer(
        { texture: fullOutTex },
        { buffer: fullReadbackBuf, bytesPerRow: fullBytesPerRow, rowsPerImage: outH },
        [outW, outH, 1],
      );
      this.device.queue.submit([finalEncoder.finish()]);

      await fullReadbackBuf.mapAsync(GPUMapMode.READ);
      const mapped = new Uint8Array(fullReadbackBuf.getMappedRange());
      const out = new Uint8ClampedArray(outW * outH * 4);
      if (fullBytesPerRow === outW * 4) {
        out.set(mapped.subarray(0, outW * outH * 4));
      } else {
        for (let y = 0; y < outH; y++) {
          const srcOff = y * fullBytesPerRow;
          out.set(mapped.subarray(srcOff, srcOff + outW * 4), y * outW * 4);
        }
      }
      fullReadbackBuf.unmap();
      options.onProgress?.(progressOffset + progressSpan);
      return out;
    }

    // Fallback path for ultra-large outputs exceeding maxTextureDimension2D.
    const out = new Uint8ClampedArray(outW * outH * 4);
    for (let i = 0; i < tiles.length; i++) {
      if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
      const t = tiles[i];
      const crop = cropRgba(rgba, width, t.srcX, t.srcY, t.srcW, t.srcH);
      const tileOut = await this._runTileReadback(crop, t.srcW, t.srcH);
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

  upscaleRgba(rgba, width, height, options = {}) {
    const run = async () => {
      if (this._destroyed) throw new Error("Upscaler has been destroyed.");
      const modelScale = this._modelScale;
      const scale = options.scale ?? modelScale;
      const srcBytes = rgba instanceof Uint8Array ? rgba : new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength);
      if (scale === modelScale) {
        return this._upscaleTiled(srcBytes, width, height, options, 0, 1);
      }
      if (modelScale === 2 && scale === 4) {
        const mid = await this._upscaleTiled(srcBytes, width, height, options, 0, 0.25);
        return this._upscaleTiled(mid, width * 2, height * 2, options, 0.25, 0.75);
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

  _uploadPresentPair(srcData, upData) {
    const outW = upData.width;
    const outH = upData.height;
    if (
      !this._presentSrcTex ||
      !this._presentUpTex ||
      this._presentW !== outW ||
      this._presentH !== outH ||
      this._presentSrcTex.width !== srcData.width ||
      this._presentSrcTex.height !== srcData.height
    ) {
      this._presentSrcTex?.destroy();
      this._presentUpTex?.destroy();
      this._presentSrcTex = this.device.createTexture({
        size: [srcData.width, srcData.height, 1],
        format: "rgba8unorm",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this._presentUpTex = this.device.createTexture({
        size: [outW, outH, 1],
        format: "rgba8unorm",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this._presentW = outW;
      this._presentH = outH;
    }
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

  async renderToCanvas(source, canvas, options = {}) {
    const scale = options.scale ?? this._modelScale;
    const split = options.split ?? 0;
    const srcData = sourceToImageData(source);
    const outRgba = await this.upscaleRgba(srcData.data, srcData.width, srcData.height, options);
    const upData = new ImageData(outRgba, srcData.width * scale, srcData.height * scale);
    this._uploadPresentPair(srcData, upData);

    if (canvas.width !== upData.width || canvas.height !== upData.height) {
      canvas.width = upData.width;
      canvas.height = upData.height;
    }
    this.presentOnly(canvas, split);
    return { width: upData.width, height: upData.height };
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

  _releaseTileResources() {
    for (const entry of this._tileCache.values()) {
      destroyTileEntry(entry);
    }
    this._tileCache.clear();
    if (this._stitchCache) {
      this._stitchCache.outTex.destroy();
      this._stitchCache.readbackBuf.destroy();
      this._stitchCache = null;
    }
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    this._releaseTileResources();
    this._presentSrcTex?.destroy();
    this._presentUpTex?.destroy();
    for (const buf of this._weightBuffers) buf.destroy();
    this._dimsBuffer.destroy();
    this._presentUniform.destroy();
  }
}
