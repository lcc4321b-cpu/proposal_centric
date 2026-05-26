from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .archive_utils import locate_member, parse_archive_uri, read_archive_bytes


LIDAR_FEATURE_DIM = 10


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def quat_wxyz_to_rotmat(q: list[float] | tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(max(w * w + x * x + y * y + z * z, 1e-12))
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def pose_matrix(translation: list[float], rotation: list[float]) -> np.ndarray:
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = quat_wxyz_to_rotmat(rotation)
    mat[:3, 3] = np.asarray(translation, dtype=np.float32)
    return mat


def resolve_sensor_path(
    filename: str | None,
    meta_path: str | Path | None,
    sensor_root: str | Path | None = None,
) -> str | Path | None:
    if not filename:
        return None
    parsed = parse_archive_uri(filename)
    if parsed is not None:
        archive_path, member = parsed
        return f"tar://{archive_path}::{member}"

    path = Path(os.path.expandvars(os.path.expanduser(str(filename))))
    if path.is_absolute():
        return path
    if sensor_root:
        root = Path(os.path.expandvars(os.path.expanduser(str(sensor_root))))
        located = locate_member(root, path.as_posix())
        if located is not None:
            return located
        return root / path
    if meta_path:
        return Path(meta_path).resolve().parent / path
    return path


def load_lidar_points(path: str | Path | None, member_index_db: str | Path | None = None) -> np.ndarray:
    if path is None:
        return np.zeros((0, 4), dtype=np.float32)

    parsed = parse_archive_uri(path)
    if parsed is not None:
        archive_path, member = parsed
        raw_bytes = read_archive_bytes(archive_path, member, member_index_db=member_index_db)
        raw = np.frombuffer(raw_bytes, dtype=np.float32)
    else:
        path_obj = Path(path)
        if not path_obj.exists():
            return np.zeros((0, 4), dtype=np.float32)
        raw = np.fromfile(str(path_obj), dtype=np.float32)
    if raw.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    if raw.size % 5 == 0:
        pts = raw.reshape(-1, 5)
    elif raw.size % 4 == 0:
        pts = raw.reshape(-1, 4)
    else:
        width = max(4, raw.size // max(1, raw.size // 4))
        pts = raw[: (raw.size // width) * width].reshape(-1, width)

    if pts.shape[1] < 4:
        pad = np.zeros((pts.shape[0], 4 - pts.shape[1]), dtype=np.float32)
        pts = np.concatenate([pts, pad], axis=1)
    return pts[:, :4].astype(np.float32, copy=False)


def sensor_to_global_matrix(record: dict[str, Any]) -> np.ndarray:
    cs = record["calibrated_sensor"]
    ego = record["ego_pose"]
    return pose_matrix(ego["translation"], ego["rotation"]) @ pose_matrix(cs["translation"], cs["rotation"])


def lidar_to_camera_points(points: np.ndarray, lidar_record: dict[str, Any], camera_record: dict[str, Any]) -> np.ndarray:
    if points.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    pts_h = np.concatenate([points[:, :3], np.ones((points.shape[0], 1), dtype=np.float32)], axis=1)
    t_global_lidar = sensor_to_global_matrix(lidar_record)
    t_global_cam = sensor_to_global_matrix(camera_record)
    t_cam_global = np.linalg.inv(t_global_cam)
    pts_cam = (t_cam_global @ t_global_lidar @ pts_h.T).T
    out = np.concatenate([pts_cam[:, :3], points[:, 3:4]], axis=1)
    return out.astype(np.float32, copy=False)


def project_camera_points(points_cam: np.ndarray, camera_record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if points_cam.size == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=bool)

    intrinsic = np.asarray(camera_record.get("intrinsic", []), dtype=np.float32)
    if intrinsic.shape != (3, 3):
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=bool)

    xyz = points_cam[:, :3]
    z = xyz[:, 2]
    valid = z > 1e-4
    if not valid.any():
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=bool)

    xyz_valid = xyz[valid]
    uvw = (intrinsic @ xyz_valid.T).T
    uv = uvw[:, :2] / np.clip(uvw[:, 2:3], a_min=1e-6, a_max=None)
    return uv.astype(np.float32, copy=False), valid


def unletterbox_boxes(boxes_xyxy: torch.Tensor, frame_meta: dict[str, Any]) -> torch.Tensor:
    if boxes_xyxy.numel() == 0:
        return boxes_xyxy.clone()
    scale = float(frame_meta.get("letterbox_scale", 1.0))
    pad_x, pad_y = frame_meta.get("letterbox_pad", [0.0, 0.0])
    pad_x = float(pad_x)
    pad_y = float(pad_y)
    boxes = boxes_xyxy.clone().float()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / max(scale, 1e-6)
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / max(scale, 1e-6)
    size = frame_meta.get("orig_size", frame_meta.get("image_size", [0, 0]))
    if len(size) >= 2:
        w = float(size[0])
        h = float(size[1])
        if w > 0 and h > 0:
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(min=0.0, max=w - 1.0)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(min=0.0, max=h - 1.0)
    return boxes


def gather_lidar_sweeps(frame_meta: dict[str, Any], max_sweeps: int) -> list[dict[str, Any]]:
    lidar_meta = frame_meta.get("lidar") or {}
    sweeps = []
    current = lidar_meta.get("current")
    if current:
        sweeps.append(current)
    sweeps.extend(list(lidar_meta.get("sweeps") or []))
    if max_sweeps > 0:
        sweeps = sweeps[:max_sweeps]
    return [s for s in sweeps if isinstance(s, dict)]


def load_projected_lidar(
    frame_meta: dict[str, Any] | None,
    sensor_root: str | Path | None = None,
    max_sweeps: int = 1,
    member_index_db: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if not frame_meta:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)

    camera_record = frame_meta.get("camera") or {}
    sweeps = gather_lidar_sweeps(frame_meta, max_sweeps=max_sweeps)
    all_points_cam = []
    all_uv = []
    meta_path = frame_meta.get("_meta_path")

    for sweep in sweeps:
        lidar_path = resolve_sensor_path(sweep.get("filename"), meta_path=meta_path, sensor_root=sensor_root)
        points = load_lidar_points(lidar_path, member_index_db=member_index_db)
        if points.size == 0:
            continue
        points_cam = lidar_to_camera_points(points, sweep, camera_record)
        uv, valid = project_camera_points(points_cam, camera_record)
        if uv.size == 0:
            continue
        visible_points = points_cam[valid]
        img_size = camera_record.get("image_size", frame_meta.get("orig_size", [0, 0]))
        if len(img_size) >= 2:
            w = float(img_size[0])
            h = float(img_size[1])
            keep = (
                (uv[:, 0] >= 0.0)
                & (uv[:, 0] < w)
                & (uv[:, 1] >= 0.0)
                & (uv[:, 1] < h)
            )
            uv = uv[keep]
            visible_points = visible_points[keep]
        if uv.size == 0:
            continue
        all_points_cam.append(visible_points.astype(np.float32, copy=False))
        all_uv.append(uv.astype(np.float32, copy=False))

    if not all_points_cam:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)
    return np.concatenate(all_points_cam, axis=0), np.concatenate(all_uv, axis=0)


def extract_proposal_lidar_stats(
    boxes_xyxy_letterbox: torch.Tensor,
    frame_meta: dict[str, Any] | None,
    sensor_root: str | Path | None = None,
    max_sweeps: int = 1,
    member_index_db: str | Path | None = None,
) -> torch.Tensor:
    points_cam, uv = load_projected_lidar(
        frame_meta,
        sensor_root=sensor_root,
        max_sweeps=max_sweeps,
        member_index_db=member_index_db,
    )
    points_t = torch.from_numpy(points_cam).to(boxes_xyxy_letterbox.device)
    uv_t = torch.from_numpy(uv).to(boxes_xyxy_letterbox.device)
    return extract_proposal_lidar_stats_from_projected(boxes_xyxy_letterbox, frame_meta, points_t, uv_t)


def extract_proposal_lidar_stats_from_projected(
    boxes_xyxy_letterbox: torch.Tensor,
    frame_meta: dict[str, Any] | None,
    points_cam: torch.Tensor | None,
    uv: torch.Tensor | None,
) -> torch.Tensor:
    if boxes_xyxy_letterbox.numel() == 0:
        return boxes_xyxy_letterbox.new_zeros((0, LIDAR_FEATURE_DIM))

    if points_cam is None or uv is None or points_cam.numel() == 0 or uv.numel() == 0:
        return boxes_xyxy_letterbox.new_zeros((boxes_xyxy_letterbox.shape[0], LIDAR_FEATURE_DIM))

    boxes_xyxy = unletterbox_boxes(boxes_xyxy_letterbox, frame_meta or {}).detach().cpu().numpy()
    points_cam_np = points_cam.detach().cpu().numpy()
    uv_np = uv.detach().cpu().numpy()
    feats = np.zeros((boxes_xyxy.shape[0], LIDAR_FEATURE_DIM), dtype=np.float32)
    num_sweeps = max(1, len(gather_lidar_sweeps(frame_meta or {}, max_sweeps=0)))

    for i, box in enumerate(boxes_xyxy):
        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        inside = (
            (uv_np[:, 0] >= x1)
            & (uv_np[:, 0] <= x2)
            & (uv_np[:, 1] >= y1)
            & (uv_np[:, 1] <= y2)
        )
        pts = points_cam_np[inside]
        area = max((x2 - x1) * (y2 - y1), 1.0)
        if pts.shape[0] == 0:
            continue
        depth = pts[:, 2]
        height = pts[:, 1]
        feats[i] = np.asarray(
            [
                float(pts.shape[0]),
                float(math.log1p(pts.shape[0])),
                float(pts.shape[0] / area),
                float(depth.mean()),
                float(depth.min()),
                float(depth.max()),
                float(depth.std()),
                float(height.mean()),
                float(height.max() - height.min()),
                float(min(1.0, pts.shape[0] / max(1.0, 64.0 * num_sweeps))),
            ],
            dtype=np.float32,
        )

    return torch.from_numpy(feats).to(boxes_xyxy_letterbox.device)
