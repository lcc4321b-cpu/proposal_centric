#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  PYTHON="python3"
fi
export PYTHONPATH="${PYTHONPATH:-}:$ROOT"

# Configs (override via env if needed)
DATA_CFG="${DATA_CFG:-configs/yolo_dataset.yaml}"
PAIR_CFG="${PAIR_CFG:-configs/pair_dataset.yaml}"
JOINT_CFG="${JOINT_CFG:-configs/joint_full.yaml}"

# YOLO pretrain hyperparams (tuned for base MacBook Air)
RUN_NAME="${RUN_NAME:-y12n_10c_mac}"
YOLO_MODEL="${YOLO_MODEL:-yolo12n.pt}"
IMG_SIZE="${IMG_SIZE:-512}"
YOLO_EPOCHS="${YOLO_EPOCHS:-100}"
YOLO_BATCH="${YOLO_BATCH:-4}"
YOLO_WORKERS="${YOLO_WORKERS:-2}"
DEVICE="${DEVICE:-cuda:0}"

export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

if [[ "${SKIP_YOLO:-0}" != "1" ]]; then
  "$PYTHON" "$ROOT/scripts/train_yolov12.py" \
    --data "$DATA_CFG" \
    --model "$YOLO_MODEL" \
    --imgsz "$IMG_SIZE" \
    --epochs "$YOLO_EPOCHS" \
    --batch "$YOLO_BATCH" \
    --workers "$YOLO_WORKERS" \
    --device "$DEVICE" \
    --name "$RUN_NAME"
fi

YOLO_BEST="$ROOT/runs_proposal_yolov12/$RUN_NAME/weights/best.pt"
if [[ "${SKIP_YOLO:-0}" == "1" ]]; then
  if [[ -z "${YOLO_WEIGHTS:-}" ]]; then
    echo "[ERR] SKIP_YOLO=1 but YOLO_WEIGHTS is not set."
    exit 1
  fi
else
  if [[ ! -f "$YOLO_BEST" ]]; then
    echo "[ERR] YOLO best.pt not found: $YOLO_BEST"
    echo "If you skipped YOLO training, set YOLO_WEIGHTS to your checkpoint."
    exit 1
  fi
  YOLO_WEIGHTS="${YOLO_WEIGHTS:-$YOLO_BEST}"
fi

"$PYTHON" "$ROOT/scripts/train_multimodal.py" \
  --joint_cfg "$JOINT_CFG" \
  --dataset_cfg "$PAIR_CFG" \
  --yolo_weights "$YOLO_WEIGHTS" \
  --yolo_data "$DATA_CFG" \
  --device "$DEVICE" \
  ${RESUME:+--resume "$RESUME"}
