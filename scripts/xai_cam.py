# scripts/xai_cam.py
import argparse
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from pcor.paths import repo_root, resolve_path
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, default="yolo12n.pt")
    ap.add_argument("--image", type=str, required=True)
    ap.add_argument("--layer", type=str, required=True, help="target layer name, e.g., model.model[0].conv")
    ap.add_argument("--method", type=str, default="gradcam", choices=["gradcam","gradcampp","eigencam"])
    ap.add_argument("--out", type=str, default="cam.png")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    root = repo_root()
    weights_path = resolve_path(args.weights, root)
    yolo = YOLO(str(weights_path))
    model = yolo.model.to(torch.device(args.device)).eval()

    # resolve layer
    target_layer = eval(f"model.{args.layer}")

    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        raise RuntimeError(f"Cannot read image: {args.image}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = img_rgb.astype(np.float32) / 255.0

    x = torch.from_numpy(img.transpose(2,0,1)).unsqueeze(0).to(torch.device(args.device))

    if args.method == "gradcam":
        cam = GradCAM(model=model, target_layers=[target_layer])
    elif args.method == "gradcampp":
        cam = GradCAMPlusPlus(model=model, target_layers=[target_layer])
    else:
        cam = EigenCAM(model=model, target_layers=[target_layer])

    # YOLO 检测没有单一“分类 target”，这里取最大激活响应做无目标 CAM（工程通用做法）
    grayscale = cam(input_tensor=x)[0]
    vis = show_cam_on_image(img, grayscale, use_rgb=True)
    vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
    cv2.imwrite(args.out, vis_bgr)

if __name__ == "__main__":
    main()
