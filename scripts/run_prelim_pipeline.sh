#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${NUSCENES_ROOT:?export NUSCENES_ROOT=/abs/path/to/nuscenes/root before running}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON="$PYTHON_BIN"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON="python"
else
  echo "Neither python3 nor python was found in PATH." >&2
  exit 1
fi

DEVICE="${DEVICE:-cuda:0}"
NUSCENES_VERSION="${NUSCENES_VERSION:-v1.0-trainval}"
MAX_SCENES="${MAX_SCENES:-12}"
META_TGZ="${META_TGZ:-$ROOT/v1.0-trainval_meta.tgz}"
BLOB_ARCHIVE_GLOB="${BLOB_ARCHIVE_GLOB:-$ROOT/v1.0-trainval*_blobs.tgz}"
MEMBER_INDEX_DB="${MEMBER_INDEX_DB:-$ROOT/runs_prelim/manifests/trainval09_10/member_index.sqlite}"
FORCE_ARCHIVES_ONLY="${FORCE_ARCHIVES_ONLY:-0}"
YOLO_EPOCHS="${YOLO_EPOCHS:-8}"
YOLO_BATCH="${YOLO_BATCH:-16}"
YOLO_WORKERS="${YOLO_WORKERS:-4}"
DATASET_ROOT="${DATASET_ROOT:-$ROOT/runs_prelim/proposal_yolo_nuscenes_mini}"
YOLO_BASE_WEIGHTS="${YOLO_BASE_WEIGHTS:-$ROOT/yolo12n.pt}"
YOLO_WEIGHTS="${YOLO_WEIGHTS:-}"

mapfile -t BLOB_ARCHIVES < <(compgen -G "$BLOB_ARCHIVE_GLOB" || true)
CONVERT_ARCHIVE_ARGS=(--metadata_archive "$META_TGZ")
if [[ ${#BLOB_ARCHIVES[@]} -gt 0 ]]; then
  CONVERT_ARCHIVE_ARGS+=(--blob_archives "${BLOB_ARCHIVES[@]}" --archives_only)
elif [[ "$FORCE_ARCHIVES_ONLY" == "1" ]]; then
  CONVERT_ARCHIVE_ARGS+=(--archives_only)
fi
if [[ -f "$MEMBER_INDEX_DB" ]]; then
  CONVERT_ARCHIVE_ARGS+=(--member_index_db "$MEMBER_INDEX_DB")
fi

mkdir -p "$ROOT/runs_prelim" "$ROOT/docs/prelim"

"$PYTHON" scripts/eval_proposals.py --help
"$PYTHON" scripts/convert_nuscenes_to_proposal_yolo.py --help

"$PYTHON" scripts/convert_nuscenes_to_proposal_yolo.py \
  --nuscenes_root "$NUSCENES_ROOT" \
  "${CONVERT_ARCHIVE_ARGS[@]}" \
  --version "$NUSCENES_VERSION" \
  --out_root "$DATASET_ROOT" \
  --split_mode official \
  --max_scenes "$MAX_SCENES" \
  --num_lidar_sweeps 1

"$PYTHON" scripts/smoke_pair_dataset.py \
  --dataset_cfg configs/pair_dataset_prelim_mini.yaml \
  --split all \
  --min_non_empty_scenes 10 \
  --out_json runs_prelim/dataset_smoke.json

if [[ -z "$YOLO_WEIGHTS" || ! -f "$YOLO_WEIGHTS" ]]; then
  "$PYTHON" scripts/train_yolov12.py \
    --data configs/yolo_dataset_prelim_mini.yaml \
    --model "$YOLO_BASE_WEIGHTS" \
    --imgsz 640 \
    --epochs "$YOLO_EPOCHS" \
    --batch "$YOLO_BATCH" \
    --workers "$YOLO_WORKERS" \
    --device "$DEVICE" \
    --project runs_prelim/yolo \
    --name prelim_mini
  YOLO_WEIGHTS="$ROOT/runs_prelim/yolo/prelim_mini/weights/best.pt"
fi

  "$PYTHON" scripts/eval_proposals.py \
  --dataset_cfg configs/pair_dataset_prelim_mini.yaml \
  --joint_cfg configs/joint_prelim_freeze.yaml \
  --split val \
  --device "$DEVICE" \
  --yolo_weights "$YOLO_WEIGHTS" \
  --yolo_data configs/yolo_dataset_prelim_mini.yaml \
  --proposal_source detector \
  --variants yolo_only \
  --out_json runs_prelim/yolo_only_eval.json

"$PYTHON" scripts/train_multimodal.py \
  --joint_cfg configs/joint_prelim_freeze.yaml \
  --dataset_cfg configs/pair_dataset_prelim_mini.yaml \
  --yolo_weights "$YOLO_WEIGHTS" \
  --yolo_data configs/yolo_dataset_prelim_mini.yaml \
  --device "$DEVICE" \
  --runs_dir runs_prelim/multimodal_freeze

HEAD_CKPT="$(ls -1 "$ROOT"/runs_prelim/multimodal_freeze/ckpt_ep*.pt | sort -V | tail -n 1)"

"$PYTHON" scripts/eval_proposals.py \
  --dataset_cfg configs/pair_dataset_prelim_mini.yaml \
  --joint_cfg configs/joint_prelim_freeze.yaml \
  --ckpt "$HEAD_CKPT" \
  --split val \
  --device "$DEVICE" \
  --yolo_weights "$YOLO_WEIGHTS" \
  --yolo_data configs/yolo_dataset_prelim_mini.yaml \
  --proposal_source detector \
  --variants yolo_only,yolo_lidar_static,yolo_lidar_visibility,yolo_lidar_visibility_temporal \
  --out_json runs_prelim/prelim_eval.json \
  --frames_json runs_prelim/prelim_frames.json

"$PYTHON" scripts/render_prelim_results.py \
  --eval_json runs_prelim/yolo_only_eval.json runs_prelim/prelim_eval.json \
  --frames_json runs_prelim/prelim_frames.json \
  --dataset_smoke_json runs_prelim/dataset_smoke.json \
  --runs_dir runs_prelim \
  --output_dir docs/prelim \
  --before_variant yolo_only \
  --after_variant yolo_lidar_visibility

"$PYTHON" scripts/update_defense_ppt_prelim.py \
  --pptx docs/sitp_pcor_defense.pptx \
  --summary_md docs/prelim/prelim_summary.md \
  --overall_chart docs/prelim/overall_metrics.png \
  --visibility_chart docs/prelim/visibility_buckets.png \
  --success_case docs/prelim/case_success.png \
  --failure_case docs/prelim/case_failure.png \
  --out_pptx docs/prelim/sitp_pcor_defense_prelim.pptx

echo "Prelim pipeline finished."
