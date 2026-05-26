#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
export PYTHONPATH="${PYTHONPATH:-}:$ROOT"

DATASET_CFG="${DATASET_CFG:-configs/pair_dataset.yaml}"
JOINT_CFG="${JOINT_CFG:-configs/joint_full.yaml}"
CKPT="${CKPT:-runs_multimodal/ckpt_ep50.pt}"
YOLO_WEIGHTS="${YOLO_WEIGHTS:-runs_proposal_yolov12/y12n_10c_mac/weights/best.pt}"
DEVICE="${DEVICE:-mps}"
SPLIT="${SPLIT:-val}"

HOOKS="${HOOKS:-model.14,model.15,model.18,model.20}"
THRES="${THRES:-0.15,0.25,0.35,0.45}"
OUT_JSON="${OUT_JSON:-runs_multimodal/hook_conf_scan.json}"

"$PYTHON" "$ROOT/scripts/scan_sim_thres.py" \
  --dataset_cfg "$DATASET_CFG" \
  --joint_cfg "$JOINT_CFG" \
  --ckpt "$CKPT" \
  --yolo_weights "$YOLO_WEIGHTS" \
  --device "$DEVICE" \
  --split "$SPLIT" \
  --hooks "$HOOKS" \
  --thres "$THRES" \
  --out_json "$OUT_JSON"
