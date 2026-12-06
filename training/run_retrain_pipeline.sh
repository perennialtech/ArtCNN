#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 perennialtech contributors
# SPDX-License-Identifier: MIT
# End-to-end training & Pareto evaluation driver for clean-still ArtCNN RGB models.
set -euo pipefail

REPO_DIR="${1:-/content/ArtCNN}"
DATA_DIR="${2:-/content/data}"
CKPT_DIR="${3:-/content/ckpts}"
LOG_DIR="${4:-/content/logs}"
WEIGHTS_DIR="${5:-/content/weights}"

mkdir -p "$CKPT_DIR" "$LOG_DIR"

export PYTHONPATH="$REPO_DIR/training"
export ARTCNN_ALEXNET_WEIGHTS="$WEIGHTS_DIR/alexnet-owt-7be5be79.pth"
export ARTCNN_LPIPS_WEIGHTS="$WEIGHTS_DIR/lpips_alex.pth"
export ARTCNN_VGG16_WEIGHTS="$WEIGHTS_DIR/vgg16-397923af.pth"
export ARTCNN_DISTS_WEIGHTS="$WEIGHTS_DIR/dists_weights.pt"

echo "[$(date -u +%H:%M:%S)] === Phase 1: 50-step smoke check (C3F8) ==="
python3 -u "$REPO_DIR/training/train_clean_stills.py" \
  --train-manifest "$DATA_DIR/train-manifest.json" --train-frames "$DATA_DIR/frames" \
  --val-manifest "$DATA_DIR/val-manifest.json" --val-frames "$DATA_DIR/frames" \
  --family c --filters 8 --blocks 3 --steps 50 --eval-every 50 --batch 32 --patch 128 --ecb \
  --use-dists --num-workers 4 --seed 42 \
  --output "$CKPT_DIR/_smoke_C3F8.npz"
rm -f "$CKPT_DIR/_smoke_C3F8.npz"
echo "[$(date -u +%H:%M:%S)] === Smoke check PASSED ==="

train_one() {
  local name="$1" family="$2" filters="$3" blocks="$4" steps="$5" lr="$6"
  echo "[$(date -u +%H:%M:%S)] === Training $name (family=$family F=$filters B=$blocks steps=$steps lr=$lr) ==="
  python3 -u "$REPO_DIR/training/train_clean_stills.py" \
    --train-manifest "$DATA_DIR/train-manifest.json" --train-frames "$DATA_DIR/frames" \
    --val-manifest "$DATA_DIR/val-manifest.json" --val-frames "$DATA_DIR/frames" \
    --family "$family" --filters "$filters" --blocks "$blocks" \
    --steps "$steps" --eval-every 2000 --batch 32 --patch 128 --lr "$lr" --ecb \
    --use-dists --num-workers 4 --seed 42 \
    --output "$CKPT_DIR/${name}.npz"
}

train_one "ArtCNN_C3F8_Clean"  "c" 8  3 12000 8e-4
train_one "ArtCNN_C4F16_Clean" "c" 16 4 12000 6e-4
train_one "ArtCNN_C4F32_Clean" "c" 32 4 14000 6e-4
train_one "ArtCNN_R6F48_Clean" "r" 48 6 16000 5e-4

echo "[$(date -u +%H:%M:%S)] === Phase 2: Sealed 150-image Pareto eval (new vs baseline) ==="
python3 -u "$REPO_DIR/training/eval_pareto.py" \
  --ckpt-dir "$CKPT_DIR" \
  --baseline-dir "$REPO_DIR/training/checkpoints" \
  --holdout-manifest "$DATA_DIR/holdout-manifest.json" \
  --frames-dir "$DATA_DIR/frames" \
  --output "$CKPT_DIR/pareto_results.json"

echo "[$(date -u +%H:%M:%S)] === ALL TRAINING & EVAL COMPLETE ==="
