#!/usr/bin/env python3
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

from pcor.paths import repo_root, resolve_path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, default="yolo12n.pt")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--contains", type=str, default="", help="filter by substring")
    args = ap.parse_args()

    root = repo_root()
    w = resolve_path(args.weights, root)

    yolo = YOLO(str(w))
    model = yolo.model.to(torch.device(args.device))

    needle = args.contains.lower().strip()
    for name, module in model.named_modules():
        if needle and needle not in name.lower() and needle not in module.__class__.__name__.lower():
            continue
        print(f"{name} -> {module.__class__.__name__}")


if __name__ == "__main__":
    main()
