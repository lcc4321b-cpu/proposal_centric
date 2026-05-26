# pcor/data/pair_dataset.py
from __future__ import annotations
import json
import os
from dataclasses import dataclass
from typing import Any, Optional
import hashlib
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from pcor.lidar_utils import load_projected_lidar

def _list_sorted_imgs(folder: str, exts: list[str]) -> list[str]:
    files = [f for f in os.listdir(folder) if any(f.lower().endswith(e) for e in exts)]
    def keyfn(x: str):
        base = os.path.splitext(x)[0]
        try:
            return int(base)
        except:
            return base
    files.sort(key=keyfn)
    return [os.path.join(folder, f) for f in files]

def _read_yolo_label(path: str) -> np.ndarray:
    # YOLO txt: cls cx cy w h (normalized)
    if not os.path.exists(path):
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            rows.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
    if len(rows) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    return np.array(rows, dtype=np.float32)


def _stable_token_to_int(token: str) -> int:
    """Map an arbitrary string token to a stable positive int (<= 2^31-1).

    This is used as a fallback if ids files contain string tokens.
    """
    h = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(h[:8], 16)  # 32-bit


def _read_ids(path: str, n_expected: int) -> np.ndarray:
    """Read per-box track ids aligned with YOLO label lines.

    File format: one id per line. Id can be an int (recommended) or a string token.
    Returns shape [N], dtype int64. Missing file -> all -1.

    IMPORTANT: ids must be line-aligned with labels (same number of rows).
    """
    if n_expected <= 0:
        return np.zeros((0,), dtype=np.int64)
    if not os.path.exists(path):
        return np.full((n_expected,), -1, dtype=np.int64)

    ids: list[int] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                ids.append(int(s))
            except ValueError:
                ids.append(_stable_token_to_int(s))

    if len(ids) != n_expected:
        raise RuntimeError(
            f"IDs/labels length mismatch for {path}: ids={len(ids)} labels={n_expected}. "
            "Re-run conversion with ids export enabled."
        )
    return np.asarray(ids, dtype=np.int64)


def _read_optional_ints(path: str, n_expected: int, missing_value: int = -1) -> np.ndarray:
    """Read optional per-box integer metadata aligned with label rows."""
    if n_expected <= 0:
        return np.zeros((0,), dtype=np.int64)
    if not path or not os.path.exists(path):
        return np.full((n_expected,), missing_value, dtype=np.int64)

    values: list[int] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                values.append(int(s))
            except ValueError as exc:
                raise RuntimeError(f"Expected integer metadata in {path}, got '{s}'.") from exc

    if len(values) != n_expected:
        raise RuntimeError(
            f"Metadata/labels length mismatch for {path}: meta={len(values)} labels={n_expected}."
        )
    return np.asarray(values, dtype=np.int64)


def _read_optional_json(path: str) -> dict[str, Any] | None:
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _letterbox(img: np.ndarray, new_size: int = 640) -> tuple[np.ndarray, float, tuple[int,int]]:
    h, w = img.shape[:2]
    scale = min(new_size / h, new_size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_size, new_size, 3), 114, dtype=np.uint8)
    top = (new_size - nh) // 2
    left = (new_size - nw) // 2
    canvas[top:top+nh, left:left+nw] = resized
    return canvas, scale, (left, top)

def _yolo_norm_to_xyxy(lbl: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    # lbl: [N,5] (cls,cx,cy,w,h) normalized
    if lbl.shape[0] == 0:
        return np.zeros((0, 6), dtype=np.float32)
    cls = lbl[:, 0:1]
    cx = lbl[:, 1] * img_w
    cy = lbl[:, 2] * img_h
    bw = lbl[:, 3] * img_w
    bh = lbl[:, 4] * img_h
    x1 = cx - bw / 2
    y1 = cy - bh / 2
    x2 = cx + bw / 2
    y2 = cy + bh / 2
    return np.concatenate([cls, x1[:,None], y1[:,None], x2[:,None], y2[:,None]], axis=1).astype(np.float32)

@dataclass
class PairSample:
    img0: torch.Tensor
    gt0: torch.Tensor   # [M,5] (cls,x1,y1,x2,y2) in resized coords
    ids0: torch.Tensor  # [M] track ids aligned with gt0 rows, -1 if unknown
    img1: torch.Tensor
    gt1: torch.Tensor
    ids1: torch.Tensor
    vis0: torch.Tensor | None = None
    vis1: torch.Tensor | None = None
    meta0: dict[str, Any] | None = None
    meta1: dict[str, Any] | None = None
    lidar0: torch.Tensor | None = None
    lidar1: torch.Tensor | None = None
    lidar_uv0: torch.Tensor | None = None
    lidar_uv1: torch.Tensor | None = None
    key0: str = ""
    key1: str = ""

class PairSequenceDataset(Dataset):
    def __init__(
        self,
        root: str,
        images_subdir: str,
        labels_subdir: str,
        imgsz: int,
        img_exts: list[str],
        ids_subdir: Optional[str] = None,
        visibility_subdir: Optional[str] = None,
        meta_subdir: Optional[str] = None,
        sensor_root: Optional[str] = None,
        member_index_db: Optional[str] = None,
        load_lidar: bool = False,
        lidar_num_sweeps: int = 1,
    ):
        self.root = root
        self.images_subdir = images_subdir
        self.labels_subdir = labels_subdir
        self.ids_subdir = ids_subdir
        self.visibility_subdir = visibility_subdir
        self.meta_subdir = meta_subdir
        self.sensor_root = sensor_root
        self.member_index_db = member_index_db
        self.load_lidar = bool(load_lidar)
        self.lidar_num_sweeps = max(1, int(lidar_num_sweeps))
        self.imgsz = imgsz
        self.img_exts = img_exts

        self.pairs: list[tuple[str, str, str, str, str, str, str, str, str, str]] = []
        # scan sequences
        for seq in sorted(os.listdir(root)):
            seq_dir = os.path.join(root, seq)
            if not os.path.isdir(seq_dir):
                continue
            img_dir = os.path.join(seq_dir, images_subdir)
            lab_dir = os.path.join(seq_dir, labels_subdir)
            ids_dir = os.path.join(seq_dir, ids_subdir) if ids_subdir else None
            vis_dir = os.path.join(seq_dir, visibility_subdir) if visibility_subdir else None
            meta_dir = os.path.join(seq_dir, meta_subdir) if meta_subdir else None
            if not os.path.isdir(img_dir):
                continue
            imgs = _list_sorted_imgs(img_dir, img_exts)
            for i in range(len(imgs) - 1):
                p0 = imgs[i]
                p1 = imgs[i + 1]
                l0 = os.path.join(lab_dir, os.path.splitext(os.path.basename(p0))[0] + ".txt")
                l1 = os.path.join(lab_dir, os.path.splitext(os.path.basename(p1))[0] + ".txt")
                id0 = os.path.join(ids_dir, os.path.splitext(os.path.basename(p0))[0] + ".txt") if ids_dir else ""
                id1 = os.path.join(ids_dir, os.path.splitext(os.path.basename(p1))[0] + ".txt") if ids_dir else ""
                vis0 = os.path.join(vis_dir, os.path.splitext(os.path.basename(p0))[0] + ".txt") if vis_dir else ""
                vis1 = os.path.join(vis_dir, os.path.splitext(os.path.basename(p1))[0] + ".txt") if vis_dir else ""
                meta0 = os.path.join(meta_dir, os.path.splitext(os.path.basename(p0))[0] + ".json") if meta_dir else ""
                meta1 = os.path.join(meta_dir, os.path.splitext(os.path.basename(p1))[0] + ".json") if meta_dir else ""
                self.pairs.append((p0, l0, id0, vis0, meta0, p1, l1, id1, vis1, meta1))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int) -> PairSample:
        p0, l0, id0p, vis0p, meta0p, p1, l1, id1p, vis1p, meta1p = self.pairs[idx]
        im0 = cv2.imread(p0)
        im1 = cv2.imread(p1)
        if im0 is None or im1 is None:
            raise RuntimeError(f"Bad image: {p0} or {p1}")

        im0 = cv2.cvtColor(im0, cv2.COLOR_BGR2RGB)
        im1 = cv2.cvtColor(im1, cv2.COLOR_BGR2RGB)

        # letterbox
        im0_lb, s0, (dx0, dy0) = _letterbox(im0, self.imgsz)
        im1_lb, s1, (dx1, dy1) = _letterbox(im1, self.imgsz)

        # Read labels in original resolution, then map them to letterbox coords.
        h0, w0 = im0.shape[:2]
        h1, w1 = im1.shape[:2]
        y0 = _read_yolo_label(l0)
        y1 = _read_yolo_label(l1)
        ids0 = _read_ids(id0p, int(y0.shape[0])) if id0p else np.full((int(y0.shape[0]),), -1, dtype=np.int64)
        ids1 = _read_ids(id1p, int(y1.shape[0])) if id1p else np.full((int(y1.shape[0]),), -1, dtype=np.int64)
        vis0 = _read_optional_ints(vis0p, int(y0.shape[0])) if vis0p else np.full((int(y0.shape[0]),), -1, dtype=np.int64)
        vis1 = _read_optional_ints(vis1p, int(y1.shape[0])) if vis1p else np.full((int(y1.shape[0]),), -1, dtype=np.int64)
        gt0 = _yolo_norm_to_xyxy(y0, w0, h0)  # [N,5]
        gt1 = _yolo_norm_to_xyxy(y1, w1, h1)

        def map_gt(gt: np.ndarray, scale: float, dx: int, dy: int) -> np.ndarray:
            if gt.shape[0] == 0:
                return np.zeros((0, 5), dtype=np.float32)
            cls = gt[:, 0:1]
            xy = gt[:, 1:5] * scale
            xy[:, [0,2]] += dx
            xy[:, [1,3]] += dy
            return np.concatenate([cls, xy], axis=1).astype(np.float32)

        gt0 = map_gt(gt0, s0, dx0, dy0)
        gt1 = map_gt(gt1, s1, dx1, dy1)

        # to torch
        t0 = torch.from_numpy(im0_lb).permute(2,0,1).float() / 255.0
        t1 = torch.from_numpy(im1_lb).permute(2,0,1).float() / 255.0
        g0 = torch.from_numpy(gt0).float()
        g1 = torch.from_numpy(gt1).float()
        i0 = torch.from_numpy(ids0).long()
        i1 = torch.from_numpy(ids1).long()
        v0 = torch.from_numpy(vis0).long()
        v1 = torch.from_numpy(vis1).long()
        meta0 = _read_optional_json(meta0p)
        meta1 = _read_optional_json(meta1p)

        def enrich_meta(meta: dict[str, Any] | None, meta_path: str, width: int, height: int, scale: float, dx: int, dy: int) -> dict[str, Any] | None:
            if meta is None:
                return None
            meta = dict(meta)
            meta["_meta_path"] = meta_path
            meta["orig_size"] = [int(width), int(height)]
            meta["letterbox_scale"] = float(scale)
            meta["letterbox_pad"] = [float(dx), float(dy)]
            meta["imgsz"] = int(self.imgsz)
            camera = dict(meta.get("camera") or {})
            camera.setdefault("image_size", [int(width), int(height)])
            meta["camera"] = camera
            return meta

        meta0 = enrich_meta(meta0, meta0p, w0, h0, s0, dx0, dy0)
        meta1 = enrich_meta(meta1, meta1p, w1, h1, s1, dx1, dy1)

        lidar0 = None
        lidar1 = None
        lidar_uv0 = None
        lidar_uv1 = None
        if self.load_lidar:
            if meta0 is not None:
                pts0, uv0 = load_projected_lidar(
                    meta0,
                    sensor_root=self.sensor_root,
                    max_sweeps=self.lidar_num_sweeps,
                    member_index_db=self.member_index_db,
                )
                lidar0 = torch.from_numpy(pts0).float()
                lidar_uv0 = torch.from_numpy(uv0).float()
            if meta1 is not None:
                pts1, uv1 = load_projected_lidar(
                    meta1,
                    sensor_root=self.sensor_root,
                    max_sweeps=self.lidar_num_sweeps,
                    member_index_db=self.member_index_db,
                )
                lidar1 = torch.from_numpy(pts1).float()
                lidar_uv1 = torch.from_numpy(uv1).float()

        return PairSample(
            img0=t0,
            gt0=g0,
            ids0=i0,
            img1=t1,
            gt1=g1,
            ids1=i1,
            vis0=v0,
            vis1=v1,
            meta0=meta0,
            meta1=meta1,
            lidar0=lidar0,
            lidar1=lidar1,
            lidar_uv0=lidar_uv0,
            lidar_uv1=lidar_uv1,
            key0=p0,
            key1=p1,
        )

def collate_pair(batch: list[PairSample]) -> dict:
    img0 = torch.stack([b.img0 for b in batch], 0)
    img1 = torch.stack([b.img1 for b in batch], 0)

    # Flatten GT with batch index: [K, 5] => (b, cls, x1, y1, x2, y2).
    def pack(gts: list[torch.Tensor]) -> torch.Tensor:
        rows = []
        for bi, gt in enumerate(gts):
            if gt.numel() == 0:
                continue
            bcol = torch.full((gt.shape[0], 1), bi, dtype=gt.dtype)
            rows.append(torch.cat([bcol, gt], dim=1))
        if len(rows) == 0:
            return torch.zeros((0, 6), dtype=torch.float32)
        return torch.cat(rows, dim=0)

    gt0 = pack([b.gt0 for b in batch])
    gt1 = pack([b.gt1 for b in batch])

    def pack_ids(ids_list: list[torch.Tensor]) -> torch.Tensor:
        rows = []
        for bi, ids in enumerate(ids_list):
            if ids.numel() == 0:
                continue
            bcol = torch.full((ids.shape[0], 1), bi, dtype=torch.long)
            rows.append(torch.cat([bcol, ids.view(-1, 1)], dim=1))  # (b, id)
        if len(rows) == 0:
            return torch.zeros((0, 2), dtype=torch.long)
        return torch.cat(rows, dim=0)

    ids0 = pack_ids([b.ids0 for b in batch])
    ids1 = pack_ids([b.ids1 for b in batch])
    vis0 = pack_ids([b.vis0 if b.vis0 is not None else torch.zeros((0,), dtype=torch.long) for b in batch])
    vis1 = pack_ids([b.vis1 if b.vis1 is not None else torch.zeros((0,), dtype=torch.long) for b in batch])
    return {
        "img0": img0,
        "gt0": gt0,
        "ids0": ids0,
        "vis0": vis0,
        "img1": img1,
        "gt1": gt1,
        "ids1": ids1,
        "vis1": vis1,
        "meta0": [b.meta0 for b in batch],
        "meta1": [b.meta1 for b in batch],
        "lidar0": [b.lidar0 for b in batch],
        "lidar1": [b.lidar1 for b in batch],
        "lidar_uv0": [b.lidar_uv0 for b in batch],
        "lidar_uv1": [b.lidar_uv1 for b in batch],
        "key0": [b.key0 for b in batch],
        "key1": [b.key1 for b in batch],
    }
