#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="${PYTHONPATH:-}:$ROOT"

DATASET_CFG="${DATASET_CFG:-configs/pair_dataset.yaml}"
JOINT_CFG="${JOINT_CFG:-configs/joint_full.yaml}"
YOLO_WEIGHTS="${YOLO_WEIGHTS:-runs_proposal_yolov12/y12n_10c_mac5/weights/best.pt}"
YOLO_DATA="${YOLO_DATA:-configs/yolo_dataset.yaml}"
DEVICE="${DEVICE:-cuda:0}"
RUNS_DIR="${RUNS_DIR:-runs_multimodal}"
HOOKS="${HOOKS:-model.14,model.15}"
THRES="${THRES:-0.15,0.25,0.35,0.45}"
SCAN_OUT="${SCAN_OUT:-runs_multimodal/hook_conf_scan.json}"
PLOT_OUT="${PLOT_OUT:-runs_multimodal/hook_conf_scan.png}"
RESUME="${RESUME:-}"

cd "$ROOT"

TRAIN_ARGS=(
  --joint_cfg "$JOINT_CFG"
  --dataset_cfg "$DATASET_CFG"
  --yolo_weights "$YOLO_WEIGHTS"
  --yolo_data "$YOLO_DATA"
  --device "$DEVICE"
)
if [[ -n "$RESUME" ]]; then
  TRAIN_ARGS+=(--resume "$RESUME")
fi

"$PYTHON" "$ROOT/scripts/train_multimodal.py" "${TRAIN_ARGS[@]}"

# pick latest checkpoint
CKPT_FILE="$(ls "$RUNS_DIR" 2>/dev/null | grep -E '^ckpt_ep[0-9]+\\.pt$' | sort -V | tail -n1 || true)"
if [[ -z "$CKPT_FILE" ]]; then
  echo "[ERR] no checkpoint found in $RUNS_DIR"
  exit 1
fi
CKPT_PATH="$RUNS_DIR/$CKPT_FILE"

"$PYTHON" "$ROOT/scripts/scan_sim_thres.py" \
  --dataset_cfg "$DATASET_CFG" \
  --joint_cfg "$JOINT_CFG" \
  --ckpt "$CKPT_PATH" \
  --yolo_weights "$YOLO_WEIGHTS" \
  --device "$DEVICE" \
  --split val \
  --hooks "$HOOKS" \
  --thres "$THRES" \
  --out_json "$SCAN_OUT"

"$PYTHON" "$ROOT/scripts/plot_scan_results.py" \
  --scan_json "$SCAN_OUT" \
  --out_png "$PLOT_OUT"

echo "[OK] scan json: $SCAN_OUT"
echo "[OK] plot png:  $PLOT_OUT"
