#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 perennialtech contributors
# SPDX-License-Identifier: MIT
# Resumable, crash-safe Colab L4 end-to-end training & Pareto evaluation driver
# for clean-still ArtCNN RGB models (Phase A skip ablation, Phase B 2x, Phase C 4x).
set -euo pipefail

REPO_DIR="${1:-/content/ArtCNN}"
DATA_DIR="${2:-/content/data}"
CKPT_DIR="${3:-/content/ckpts}"
LOG_DIR="${4:-/content/logs}"
WEIGHTS_DIR="${5:-/content/weights}"

PHASE="${PHASE:-all}"                # all | A | B | C
SKIP_MODE_C3F8="${SKIP_MODE_C3F8:-catmull_rom}"   # Locked by Phase A (p=0.0005, +0.148 dB)
SKIP_MODE_LARGE="${SKIP_MODE_LARGE:-bilinear}"     # Locked by Phase A (p=0.0005, +0.033 dB)
HF_REPO="${HF_REPO:-8q0sb/artcnn-clean-stills-v2}"
HF_PREFIX="${HF_PREFIX:-pareto-max}"
LAZY_ARGS="${LAZY_ARGS:---lazy --num-workers 4}"
SEED="${SEED:-42}"

if [ -f "$DATA_DIR/val-v3-manifest.json" ]; then
  VAL_MANIFEST="$DATA_DIR/val-v3-manifest.json"
else
  VAL_MANIFEST="$DATA_DIR/val-manifest.json"
fi
HOLDOUT_V2_MANIFEST="$DATA_DIR/holdout-manifest.json"
HOLDOUT_V3_MANIFEST="$DATA_DIR/holdout-v3-manifest.json"

mkdir -p \
  "$CKPT_DIR/ablation_skip/bilinear" \
  "$CKPT_DIR/ablation_skip/catmull_rom" \
  "$CKPT_DIR/teachers" \
  "$CKPT_DIR/stage1_2x" \
  "$CKPT_DIR/final_2x" \
  "$CKPT_DIR/stage1_4x" \
  "$CKPT_DIR/final_4x" \
  "$LOG_DIR"

export PYTHONPATH="$REPO_DIR/training"
export ARTCNN_ALEXNET_WEIGHTS="$WEIGHTS_DIR/alexnet-owt-7be5be79.pth"
export ARTCNN_LPIPS_WEIGHTS="$WEIGHTS_DIR/lpips_alex.pth"
export ARTCNN_VGG16_WEIGHTS="$WEIGHTS_DIR/vgg16-397923af.pth"
export ARTCNN_DISTS_WEIGHTS="$WEIGHTS_DIR/dists_weights.pt"

log() {
  echo "[$(date -u +%H:%M:%S)] $*"
}

log "Using dev validation manifest: $VAL_MANIFEST"

hf_upload() {
  local local_path="$1"
  local remote_rel="$2"
  if [ -z "${HF_TOKEN:-}" ]; then
    return 0
  fi
  if [ ! -f "$local_path" ]; then
    return 0
  fi
  log "Uploading $local_path -> hf://datasets/$HF_REPO/$HF_PREFIX/$remote_rel"
  python3 - "$local_path" "$HF_REPO" "$HF_PREFIX/$remote_rel" <<'PY' || log "WARNING: HF upload failed for $local_path (continuing)"
import os, sys
from huggingface_hub import HfApi
local_path, repo_id, path_in_repo = sys.argv[1], sys.argv[2], sys.argv[3]
HfApi(token=os.environ["HF_TOKEN"]).upload_file(
    path_or_fileobj=local_path,
    path_in_repo=path_in_repo,
    repo_id=repo_id,
    repo_type="dataset",
)
PY
}

train_stage1() {
  local name="$1" family="$2" filters="$3" blocks="$4" scale="$5" skip_mode="$6"
  local steps="$7" lr="$8" patch="$9" patch_final="${10}" batch="${11}" out="${12}"
  local teacher="${13:-}"
  if [ -f "${out}.done" ]; then
    log "=== Skipping Stage-1 $name (already completed) ==="
    return 0
  fi
  log "=== Stage-1 $name (family=$family F=$filters B=$blocks scale=${scale}x skip=$skip_mode steps=$steps lr=$lr patch=${patch}->${patch_final}) ==="
  local extra=()
  if [ -n "$teacher" ]; then
    extra+=(--teacher "$teacher" --teacher-weight 0.35 --teacher-edge-weight 0.08)
  fi
  # shellcheck disable=SC2086
  python3 -u "$REPO_DIR/training/train_clean_stills.py" \
    --train-manifest "$DATA_DIR/train-manifest.json" --train-frames "$DATA_DIR/frames" \
    --val-manifest "$VAL_MANIFEST" --val-frames "$DATA_DIR/frames" \
    --stage 1 --family "$family" --filters "$filters" --blocks "$blocks" \
    --scale "$scale" --skip-mode "$skip_mode" \
    --steps "$steps" --eval-every 2000 --batch "$batch" \
    --patch "$patch" --patch-final "$patch_final" --patch-final-frac 0.20 \
    --lr "$lr" --ecb --qat-frac 0.0 --compile --seed "$SEED" \
    $LAZY_ARGS "${extra[@]}" \
    --output "$out" | tee "$LOG_DIR/${name}_stage1.log"
  touch "${out}.done"
  hf_upload "$out" "checkpoints/$(basename "$(dirname "$out")")/$(basename "$out")"
}

train_stage2_soup() {
  local name="$1" family="$2" filters="$3" blocks="$4" scale="$5" skip_mode="$6"
  local steps="$7" lr="$8" patch="$9" batch="${10}" stage1_npz="${11}" out="${12}"
  local teacher="${13:-}"
  if [ -f "${out}.done" ]; then
    log "=== Skipping Stage-2+Soup $name (already completed) ==="
    return 0
  fi
  log "=== Stage-2+Soup $name (init=$stage1_npz steps=$steps lr=$lr patch=$patch) ==="
  local raw_out="${out%.npz}.stage2_raw.npz"
  local extra=()
  if [ -n "$teacher" ]; then
    extra+=(--teacher "$teacher" --teacher-weight 0.20 --teacher-edge-weight 0.05)
  fi
  # shellcheck disable=SC2086
  python3 -u "$REPO_DIR/training/train_clean_stills.py" \
    --train-manifest "$DATA_DIR/train-manifest.json" --train-frames "$DATA_DIR/frames" \
    --val-manifest "$VAL_MANIFEST" --val-frames "$DATA_DIR/frames" \
    --stage 2 --init-from "$stage1_npz" --soup-with "$stage1_npz" \
    --stage2-raw-output "$raw_out" \
    --family "$family" --filters "$filters" --blocks "$blocks" \
    --scale "$scale" --skip-mode "$skip_mode" \
    --steps "$steps" --eval-every 2000 --batch "$batch" --patch "$patch" \
    --lr "$lr" --ecb --qat-frac 0.5 --dists-weight 0.025 --lpips-weight 0.03 \
    --ldl-weight 0.50 --dists-every 2 --psnr-guardrail 0.35 --compile --seed "$SEED" \
    $LAZY_ARGS "${extra[@]}" \
    --output "$out" | tee "$LOG_DIR/${name}_stage2.log"
  touch "${out}.done"
  hf_upload "$out" "checkpoints/$(basename "$(dirname "$out")")/$(basename "$out")"
}

# =============================================================================
# Phase A: Skip-mode ablation (C3F8 & C4F32 bilinear vs catmull_rom, paired CIs)
# =============================================================================
if [ "$PHASE" = "all" ] || [ "$PHASE" = "A" ]; then
  log "=== PHASE A: Skip-mode ablation (C3F8 & C4F32 bilinear vs catmull_rom) ==="
  for sm in bilinear catmull_rom; do
    train_stage1 "Ablation_C3F8_${sm}"  "c" 8  3 2 "$sm" 8000 8e-4 128 0 32 "$CKPT_DIR/ablation_skip/${sm}/ArtCNN_C3F8.npz"
    train_stage1 "Ablation_C4F32_${sm}" "c" 32 4 2 "$sm" 8000 6e-4 128 0 32 "$CKPT_DIR/ablation_skip/${sm}/ArtCNN_C4F32.npz"
  done
  python3 -u "$REPO_DIR/training/eval_pareto.py" \
    --scale 2 \
    --ckpt-dir "$CKPT_DIR/ablation_skip/catmull_rom" \
    --baseline-dir "$CKPT_DIR/ablation_skip/bilinear" \
    --holdout-manifest "$VAL_MANIFEST" \
    --frames-dir "$DATA_DIR/frames" \
    --output "$CKPT_DIR/ablation_skip/dev_skip_ablation.json" | tee "$LOG_DIR/phase_a_eval.log"
  hf_upload "$CKPT_DIR/ablation_skip/dev_skip_ablation.json" "eval/dev_skip_ablation.json"
fi

# =============================================================================
# Phase B: 2x R8F64 Teacher -> 2x C3F8, C4F32, R6F48 (Stage 1 + Stage 2 + Soup) -> Sealed 2x Eval
# =============================================================================
if [ "$PHASE" = "all" ] || [ "$PHASE" = "B" ]; then
  log "=== PHASE B: 2x Teacher + Students (skip_c3f8=$SKIP_MODE_C3F8 skip_large=$SKIP_MODE_LARGE) ==="
  TEACHER_2X="$CKPT_DIR/teachers/ArtCNN_R8F64_Teacher_2x.npz"
  train_stage1 "Teacher_R8F64_2x" "r" 64 8 2 "$SKIP_MODE_LARGE" 24000 4e-4 128 192 24 "$TEACHER_2X"

  # 2x C3F8
  S1_C3F8="$CKPT_DIR/stage1_2x/ArtCNN_C3F8_Clean.npz"
  OUT_C3F8="$CKPT_DIR/final_2x/ArtCNN_C3F8_Clean.npz"
  train_stage1     "C3F8_2x"  "c" 8  3 2 "$SKIP_MODE_C3F8" 24000 8e-4 128 192 32 "$S1_C3F8"  "$TEACHER_2X"
  train_stage2_soup "C3F8_2x" "c" 8  3 2 "$SKIP_MODE_C3F8"  6000 1e-4 192 24 "$S1_C3F8"  "$OUT_C3F8" "$TEACHER_2X"

  # 2x C4F32
  S1_C4F32="$CKPT_DIR/stage1_2x/ArtCNN_C4F32_Clean.npz"
  OUT_C4F32="$CKPT_DIR/final_2x/ArtCNN_C4F32_Clean.npz"
  train_stage1     "C4F32_2x"  "c" 32 4 2 "$SKIP_MODE_LARGE" 28000 6e-4 128 192 32 "$S1_C4F32" "$TEACHER_2X"
  train_stage2_soup "C4F32_2x" "c" 32 4 2 "$SKIP_MODE_LARGE"  6000 8e-5 192 24 "$S1_C4F32" "$OUT_C4F32" "$TEACHER_2X"

  # 2x R6F48
  S1_R6F48="$CKPT_DIR/stage1_2x/ArtCNN_R6F48_Clean.npz"
  OUT_R6F48="$CKPT_DIR/final_2x/ArtCNN_R6F48_Clean.npz"
  train_stage1     "R6F48_2x"  "r" 48 6 2 "$SKIP_MODE_LARGE" 28000 5e-4 128 192 24 "$S1_R6F48" "$TEACHER_2X"
  train_stage2_soup "R6F48_2x" "r" 48 6 2 "$SKIP_MODE_LARGE"  6000 6e-5 192 16 "$S1_R6F48" "$OUT_R6F48" "$TEACHER_2X"

  log "=== Phase B Sealed 2x Holdout Eval (v2 121-image apples-to-apples vs baseline checkpoints) ==="
  python3 -u "$REPO_DIR/training/eval_pareto.py" \
    --scale 2 \
    --ckpt-dir "$CKPT_DIR/final_2x" \
    --baseline-dir "$REPO_DIR/training/checkpoints" \
    --holdout-manifest "$HOLDOUT_V2_MANIFEST" \
    --frames-dir "$DATA_DIR/frames" \
    --output "$CKPT_DIR/final_2x/pareto_results_2x.json" | tee "$LOG_DIR/phase_b_eval_v2.log"
  hf_upload "$CKPT_DIR/final_2x/pareto_results_2x.json" "eval/pareto_results_2x.json"

  if [ -f "$HOLDOUT_V3_MANIFEST" ]; then
    log "=== Phase B Sealed 2x Holdout Eval (v3 210-image fresh sealed holdout) ==="
    python3 -u "$REPO_DIR/training/eval_pareto.py" \
      --scale 2 \
      --ckpt-dir "$CKPT_DIR/final_2x" \
      --baseline-dir "$REPO_DIR/training/checkpoints" \
      --holdout-manifest "$HOLDOUT_V3_MANIFEST" \
      --frames-dir "$DATA_DIR/frames" \
      --output "$CKPT_DIR/final_2x/pareto_results_2x_v3.json" | tee "$LOG_DIR/phase_b_eval_v3.log"
    hf_upload "$CKPT_DIR/final_2x/pareto_results_2x_v3.json" "eval/pareto_results_2x_v3.json"
  fi
fi

# =============================================================================
# Phase C: 4x R8F64_4x Teacher -> native 4x C3F8_4x, C4F32_4x -> Sealed 4x Eval vs Chained 2x->2x
# =============================================================================
if [ "$PHASE" = "all" ] || [ "$PHASE" = "C" ]; then
  log "=== PHASE C: Native 4x Teacher + Students (skip_c3f8=$SKIP_MODE_C3F8 skip_large=$SKIP_MODE_LARGE) ==="
  TEACHER_4X="$CKPT_DIR/teachers/ArtCNN_R8F64_Teacher_4x.npz"
  train_stage1 "Teacher_R8F64_4x" "r" 64 8 4 "$SKIP_MODE_LARGE" 24000 4e-4 192 256 24 "$TEACHER_4X"

  # 4x C3F8_4x
  S1_C3F8_4X="$CKPT_DIR/stage1_4x/ArtCNN_C3F8_Clean_4x.npz"
  OUT_C3F8_4X="$CKPT_DIR/final_4x/ArtCNN_C3F8_Clean_4x.npz"
  train_stage1     "C3F8_4x"  "c" 8  3 4 "$SKIP_MODE_C3F8" 24000 8e-4 192 256 32 "$S1_C3F8_4X"  "$TEACHER_4X"
  train_stage2_soup "C3F8_4x" "c" 8  3 4 "$SKIP_MODE_C3F8"  6000 1e-4 256 24 "$S1_C3F8_4X"  "$OUT_C3F8_4X" "$TEACHER_4X"

  # 4x C4F32_4x
  S1_C4F32_4X="$CKPT_DIR/stage1_4x/ArtCNN_C4F32_Clean_4x.npz"
  OUT_C4F32_4X="$CKPT_DIR/final_4x/ArtCNN_C4F32_Clean_4x.npz"
  train_stage1     "C4F32_4x"  "c" 32 4 4 "$SKIP_MODE_LARGE" 28000 6e-4 192 256 32 "$S1_C4F32_4X" "$TEACHER_4X"
  train_stage2_soup "C4F32_4x" "c" 32 4 4 "$SKIP_MODE_LARGE"  6000 8e-5 256 24 "$S1_C4F32_4X" "$OUT_C4F32_4X" "$TEACHER_4X"

  log "=== Phase C Sealed 4x Holdout Eval (v2 121-image: native 4x vs chained 2x->2x) ==="
  python3 -u "$REPO_DIR/training/eval_pareto.py" \
    --scale 4 \
    --ckpt-dir "$CKPT_DIR/final_4x" \
    --chained-2x-dir "$CKPT_DIR/final_2x" \
    --holdout-manifest "$HOLDOUT_V2_MANIFEST" \
    --frames-dir "$DATA_DIR/frames" \
    --output "$CKPT_DIR/final_4x/pareto_results_4x.json" | tee "$LOG_DIR/phase_c_eval_v2.log"
  hf_upload "$CKPT_DIR/final_4x/pareto_results_4x.json" "eval/pareto_results_4x.json"

  if [ -f "$HOLDOUT_V3_MANIFEST" ]; then
    log "=== Phase C Sealed 4x Holdout Eval (v3 210-image fresh sealed holdout) ==="
    python3 -u "$REPO_DIR/training/eval_pareto.py" \
      --scale 4 \
      --ckpt-dir "$CKPT_DIR/final_4x" \
      --chained-2x-dir "$CKPT_DIR/final_2x" \
      --holdout-manifest "$HOLDOUT_V3_MANIFEST" \
      --frames-dir "$DATA_DIR/frames" \
      --output "$CKPT_DIR/final_4x/pareto_results_4x_v3.json" | tee "$LOG_DIR/phase_c_eval_v3.log"
    hf_upload "$CKPT_DIR/final_4x/pareto_results_4x_v3.json" "eval/pareto_results_4x_v3.json"
  fi
fi

log "=== ALL REQUESTED PHASES ($PHASE) COMPLETE ==="
