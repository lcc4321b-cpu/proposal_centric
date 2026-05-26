# scripts/train_yolov12.py
from ultralytics import YOLO
import torch
import warnings
import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pcor.paths import repo_root, resolve_path
from pcor.runtime import resolve_device

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="configs/yolo_dataset.yaml")
    ap.add_argument("--model", type=str, default="yolo12n.pt")  # YOLO12 权重
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", type=str, default="")
    ap.add_argument("--project", type=str, default="runs_proposal_yolov12")
    ap.add_argument("--name", type=str, default="yolov12_i2")
    args = ap.parse_args()

    # urllib3 v2 on macOS system Python may warn about LibreSSL; it's non-fatal for training.
    warnings.filterwarnings("ignore", message="urllib3 v2 only supports OpenSSL*")

    args.device = resolve_device(args.device)
    print(f"[Info] Using device: {args.device} (cuda={torch.cuda.is_available()}, mps={torch.backends.mps.is_available()})")

    root = repo_root()
    data_path = resolve_path(args.data, root)
    model_path = resolve_path(args.model, root)

    project_path = resolve_path(args.project, root)
    model = YOLO(str(model_path))
    model.train(
        data=str(data_path),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(project_path),
        name=args.name,
        pretrained=True,
    )

if __name__ == "__main__":
    main()
