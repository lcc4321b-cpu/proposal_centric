#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p runs_prelim/logs docs/prelim

RUN_TS="$(date +%Y%m%d_%H%M%S)"
LOG="runs_prelim/logs/demo_formal_${RUN_TS}.log"
exec > >(tee -a "$LOG") 2>&1

echo "[INFO] start_ts=$RUN_TS"
echo "[INFO] host=$(hostname) pwd=$(pwd)"

NUSCENES_ROOT="${NUSCENES_ROOT:-$ROOT}"
META_TGZ="${META_TGZ:-$ROOT/v1.0-trainval_meta.tgz}"
BLOB_ARCHIVE_GLOB="${BLOB_ARCHIVE_GLOB:-$ROOT/v1.0-trainval*_blobs.tgz}"
MEMBER_INDEX_DB="${MEMBER_INDEX_DB:-$ROOT/runs_prelim/manifests/trainval09_10/member_index.sqlite}"
DEVICE="${DEVICE:-cuda:0}"
FORCE_ARCHIVES_ONLY="${FORCE_ARCHIVES_ONLY:-0}"

mapfile -t BLOB_ARCHIVES < <(compgen -G "$BLOB_ARCHIVE_GLOB" || true)
CONVERT_ARCHIVE_ARGS=(--metadata_archive "$META_TGZ")
if [[ ${#BLOB_ARCHIVES[@]} -gt 0 ]]; then
  CONVERT_ARCHIVE_ARGS+=(--blob_archives "${BLOB_ARCHIVES[@]}" --archives_only)
elif [[ "$FORCE_ARCHIVES_ONLY" == "1" ]]; then
  CONVERT_ARCHIVE_ARGS+=(--archives_only)
else
  echo "[WARN] no blob archives matched BLOB_ARCHIVE_GLOB=$BLOB_ARCHIVE_GLOB; convert will rely on auto discovery/local files"
fi
if [[ -f "$MEMBER_INDEX_DB" ]]; then
  CONVERT_ARCHIVE_ARGS+=(--member_index_db "$MEMBER_INDEX_DB")
fi

if [[ ! -x .venv/bin/python || ! -f .venv/bin/activate || ! -x .venv/bin/pip ]]; then
  echo "[INFO] rebuilding .venv"
  rm -rf .venv
  if ! python3 -m venv .venv; then
    echo "[WARN] python3 -m venv failed, falling back to virtualenv"
  fi
  if [[ ! -x .venv/bin/python || ! -f .venv/bin/activate || ! -x .venv/bin/pip ]]; then
    rm -rf .venv
    python3 -m virtualenv .venv
  fi
fi

PYTHON=".venv/bin/python"

"$PYTHON" -m pip install --upgrade pip setuptools wheel

MISSING="$(
"$PYTHON" - <<'PY'
import importlib
required = ["torch", "ultralytics", "nuscenes", "pyquaternion", "PIL", "yaml"]
missing = []
for name in required:
    try:
        importlib.import_module(name)
    except Exception:
        missing.append(name)
print(" ".join(missing))
PY
)"

if [[ -n "$MISSING" ]]; then
  echo "[INFO] installing missing packages: $MISSING"
  "$PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cu116 \
    torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1+cu116
  "$PYTHON" -m pip install \
    ultralytics nuscenes-devkit pyquaternion pillow numpy \
    matplotlib opencv-python pyyaml tqdm scipy wandb \
    'urllib3<2' 'python-pptx>=0.6.23'
fi

"$PYTHON" - <<'PY'
import importlib
mods = ["torch", "ultralytics", "nuscenes", "pyquaternion", "PIL", "yaml"]
status = {}
for name in mods:
    try:
        mod = importlib.import_module(name)
        status[name] = getattr(mod, "__version__", True)
    except Exception as exc:
        status[name] = f"FAIL: {exc}"
print(status)
PY

"$PYTHON" - <<'PY'
import torch
print({
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "device_count": torch.cuda.device_count(),
})
PY

BACKUP_TS="$(date +%Y%m%d_%H%M%S)"
for path in \
  runs_prelim/proposal_yolo_nuscenes_mini \
  runs_prelim/dataset_smoke.json \
  runs_prelim/yolo \
  runs_prelim/yolo_only_eval.json \
  runs_prelim/multimodal_freeze \
  runs_prelim/prelim_eval.json \
  runs_prelim/prelim_frames.json; do
  if [[ -e "$path" ]]; then
    mv "$path" "${path}.bak_${BACKUP_TS}"
    echo "[INFO] backed up $path -> ${path}.bak_${BACKUP_TS}"
  fi
done

echo "[PHASE1] full mini conversion"
"$PYTHON" scripts/convert_nuscenes_to_proposal_yolo.py \
  --nuscenes_root "$NUSCENES_ROOT" \
  "${CONVERT_ARCHIVE_ARGS[@]}" \
  --out_root "$ROOT/runs_prelim/proposal_yolo_nuscenes_mini" \
  --version v1.0-trainval \
  --split_mode official \
  --max_scenes 12 \
  --num_lidar_sweeps 1 2>&1 | tee runs_prelim/logs/convert_mini.log

echo "[PHASE1] dataset smoke"
"$PYTHON" scripts/smoke_pair_dataset.py \
  --dataset_cfg configs/pair_dataset_prelim_mini.yaml \
  --split all \
  --min_non_empty_scenes 10 \
  --out_json runs_prelim/dataset_smoke.json 2>&1 | tee runs_prelim/logs/dataset_smoke.log

echo "[PHASE2] yolo short training"
"$PYTHON" scripts/train_yolov12.py \
  --data configs/yolo_dataset_prelim_mini.yaml \
  --model yolo12n.pt \
  --imgsz 640 \
  --epochs 8 \
  --batch 16 \
  --workers 4 \
  --device "$DEVICE" \
  --project runs_prelim/yolo \
  --name prelim_mini 2>&1 | tee runs_prelim/logs/train_yolo.log

echo "[PHASE2] yolo-only eval"
"$PYTHON" scripts/eval_proposals.py \
  --dataset_cfg configs/pair_dataset_prelim_mini.yaml \
  --joint_cfg configs/joint_prelim_freeze.yaml \
  --split val \
  --device "$DEVICE" \
  --yolo_weights runs_prelim/yolo/prelim_mini/weights/best.pt \
  --yolo_data configs/yolo_dataset_prelim_mini.yaml \
  --proposal_source detector \
  --variants yolo_only \
  --out_json runs_prelim/yolo_only_eval.json 2>&1 | tee runs_prelim/logs/eval_yolo_only.log

echo "[PHASE3] proposal head training"
"$PYTHON" scripts/train_multimodal.py \
  --joint_cfg configs/joint_prelim_freeze.yaml \
  --dataset_cfg configs/pair_dataset_prelim_mini.yaml \
  --yolo_weights runs_prelim/yolo/prelim_mini/weights/best.pt \
  --yolo_data configs/yolo_dataset_prelim_mini.yaml \
  --device "$DEVICE" \
  --runs_dir runs_prelim/multimodal_freeze 2>&1 | tee runs_prelim/logs/train_head.log

HEAD_CKPT="$(ls -1 runs_prelim/multimodal_freeze/ckpt_ep*.pt | sort -V | tail -n 1)"
echo "[INFO] head_ckpt=$HEAD_CKPT"

echo "[PHASE3] proposal eval"
"$PYTHON" scripts/eval_proposals.py \
  --dataset_cfg configs/pair_dataset_prelim_mini.yaml \
  --joint_cfg configs/joint_prelim_freeze.yaml \
  --ckpt "$HEAD_CKPT" \
  --split val \
  --device "$DEVICE" \
  --yolo_weights runs_prelim/yolo/prelim_mini/weights/best.pt \
  --yolo_data configs/yolo_dataset_prelim_mini.yaml \
  --proposal_source detector \
  --variants yolo_only,yolo_lidar_static,yolo_lidar_visibility,yolo_lidar_visibility_temporal \
  --out_json runs_prelim/prelim_eval.json \
  --frames_json runs_prelim/prelim_frames.json 2>&1 | tee runs_prelim/logs/eval_prelim.log

echo "[PHASE4-5] render outputs"
"$PYTHON" scripts/render_prelim_results.py \
  --eval_json runs_prelim/yolo_only_eval.json runs_prelim/prelim_eval.json \
  --frames_json runs_prelim/prelim_frames.json \
  --dataset_smoke_json runs_prelim/dataset_smoke.json \
  --runs_dir runs_prelim \
  --output_dir docs/prelim \
  --before_variant yolo_only \
  --after_variant yolo_lidar_visibility 2>&1 | tee runs_prelim/logs/render_prelim.log

"$PYTHON" scripts/update_defense_ppt_prelim.py \
  --pptx docs/sitp_pcor_defense.pptx \
  --summary_md docs/prelim/prelim_summary.md \
  --overall_chart docs/prelim/overall_metrics.png \
  --visibility_chart docs/prelim/visibility_buckets.png \
  --success_case docs/prelim/case_success.png \
  --failure_case docs/prelim/case_failure.png \
  --out_pptx docs/prelim/sitp_pcor_defense_prelim.pptx 2>&1 | tee runs_prelim/logs/update_ppt.log

echo "[DONE] prelim formal chain completed"
