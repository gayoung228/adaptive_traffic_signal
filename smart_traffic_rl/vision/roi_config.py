"""Polygon ROI configuration management for 4-way intersection lanes (N, S, E, W).

Pure Python + NumPy (no ROS 2 or Gazebo runtime dependency).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

LANE_ORDER: Tuple[str, str, str, str] = ("N", "S", "E", "W")
DEFAULT_ROI_PATH = Path(__file__).resolve().parent / "roi_config.json"


@dataclass
class ROIConfig:
    """Four directional polygon ROIs defined in pixel coordinates."""

    image_size: Tuple[int, int]  # (width, height)
    polygons: Dict[str, np.ndarray]  # lane -> int32 array shape (M, 2)

    def scaled_polygons(self, width: int, height: int) -> Dict[str, np.ndarray]:
        """Return polygons scaled to the target (width, height) frame resolution."""
        ref_w, ref_h = self.image_size
        if ref_w == width and ref_h == height:
            return {k: v.astype(np.int32) for k, v in self.polygons.items()}
        sx = float(width) / float(ref_w)
        sy = float(height) / float(ref_h)
        out: Dict[str, np.ndarray] = {}
        for lane, pts in self.polygons.items():
            scaled = np.empty_like(pts, dtype=np.float32)
            scaled[:, 0] = pts[:, 0] * sx
            scaled[:, 1] = pts[:, 1] * sy
            out[lane] = np.round(scaled).astype(np.int32)
        return out

    def to_dict(self) -> dict:
        return {
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "rois": {
                lane: [[int(x), int(y)] for x, y in self.polygons[lane].tolist()]
                for lane in LANE_ORDER
            },
        }


def load_roi_config(path: str | Path = DEFAULT_ROI_PATH) -> ROIConfig:
    """Load ROI polygons from a JSON configuration file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    img_w, img_h = raw.get("image_size", [1280, 720])
    rois_raw = raw["rois"]
    polygons: Dict[str, np.ndarray] = {}
    for lane in LANE_ORDER:
        if lane not in rois_raw:
            raise KeyError(f"Missing lane '{lane}' in ROI config: {cfg_path}")
        pts = np.asarray(rois_raw[lane], dtype=np.int32)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
            raise ValueError(f"Lane '{lane}' polygon must have shape (>=3, 2), got {pts.shape}")
        polygons[lane] = pts

    return ROIConfig(image_size=(int(img_w), int(img_h)), polygons=polygons)


def save_roi_config(
    polygons: Mapping[str, Sequence[Sequence[float]]],
    image_size: Tuple[int, int] = (1280, 720),
    path: str | Path = DEFAULT_ROI_PATH,
) -> Path:
    """Save 4-lane ROI polygons to JSON."""
    cfg = ROIConfig(
        image_size=(int(image_size[0]), int(image_size[1])),
        polygons={
            lane: np.round(np.asarray(polygons[lane], dtype=np.float32)).astype(np.int32)
            for lane in LANE_ORDER
        },
    )
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    return cfg_path


def project_world_points_to_image(
    world_points: Iterable[Sequence[float]],
    cam_pos: Sequence[float],
    cam_rpy: Sequence[float],
    image_size: Tuple[int, int] = (1280, 720),
    hfov_rad: float = 1.309,
) -> List[Tuple[int, int]]:
    """Project 3D Gazebo world points (x, y, z) to 2D image pixels (u, v).

    Gazebo camera convention: +X optical forward, +Y left, +Z up,
    pose orientation R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
    Used only for offline initial ROI generation / setup, never during YOLO inference.
    """
    roll, pitch, yaw = float(cam_rpy[0]), float(cam_rpy[1]), float(cam_rpy[2])
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    r_wc = rz @ ry @ rx
    r_cw = r_wc.T
    cam_origin = np.asarray(cam_pos, dtype=np.float64)

    width, height = int(image_size[0]), int(image_size[1])
    fx = (width / 2.0) / math.tan(hfov_rad / 2.0)
    fy = fx

    pixels: List[Tuple[int, int]] = []
    for pt in world_points:
        p_w = np.asarray(pt, dtype=np.float64)
        p_c = r_cw @ (p_w - cam_origin)
        if p_c[0] <= 0.1:
            raise ValueError(f"Point {pt} is behind the camera (depth={p_c[0]:.2f})")
        u = width / 2.0 - fx * (p_c[1] / p_c[0])
        v = height / 2.0 - fy * (p_c[2] / p_c[0])
        u_clamped = int(round(min(max(u, 0.0), width - 1.0)))
        v_clamped = int(round(min(max(v, 0.0), height - 1.0)))
        pixels.append((u_clamped, v_clamped))
    return pixels
