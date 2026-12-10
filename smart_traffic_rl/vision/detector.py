"""YOLOv8n CCTV vehicle detector and 4-lane polygon ROI counter.

IMPORTANT DESIGN PRINCIPLE:
- Takes ONLY an RGB/BGR camera frame as input (never reads simulator Ground Truth).
- Zero dependency on Gazebo or ROS 2 so it can run directly on TOPST edge boards.
- Supports PyTorch (`yolov8n.pt`) and ONNX (`yolov8n.onnx`) weights via Ultralytics.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .roi_config import DEFAULT_ROI_PATH, LANE_ORDER, ROIConfig, load_roi_config

# Pretrained COCO vehicle class IDs: car(2), bus(5), truck(7)
DEFAULT_VEHICLE_CLASSES: Dict[int, str] = {
    2: "car",
    5: "bus",
    7: "truck",
}

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "yolov8n.pt"


@dataclass
class VehicleDetection:
    """Single vehicle bounding box with bottom-center anchor and lane assignment."""

    bbox: Tuple[int, int, int, int]          # (x1, y1, x2, y2)
    bottom_center: Tuple[float, float]       # ((x1 + x2) / 2, y2)
    class_id: int
    class_name: str
    confidence: float
    lane: Optional[str]                      # 'N', 'S', 'E', 'W', or None (outside ROIs)


@dataclass
class DetectionResult:
    """Frame-level detection output and [N, S, E, W] waiting vehicle counts."""

    counts: List[int]                        # Ordered [N, S, E, W]
    counts_dict: Dict[str, int]              # {'N': ..., 'S': ..., 'E': ..., 'W': ...}
    detections: List[VehicleDetection]
    inference_ms: float
    polygons: Dict[str, np.ndarray]          # Scaled ROI polygons for this frame


class VehicleLaneDetector:
    """Detects vehicles from a CCTV image using YOLOv8n and counts vehicles per ROI lane."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        roi_config: str | Path | ROIConfig = DEFAULT_ROI_PATH,
        conf_threshold: float = 0.22,
        iou_threshold: float = 0.45,
        imgsz: int = 1280,
        device: Optional[str] = None,
        vehicle_classes: Optional[Dict[int, str]] = None,
    ) -> None:
        from ultralytics import YOLO

        self.model_path = Path(model_path)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.vehicle_classes = dict(vehicle_classes or DEFAULT_VEHICLE_CLASSES)
        self._class_id_list = sorted(self.vehicle_classes.keys())

        if isinstance(roi_config, ROIConfig):
            self.roi_config = roi_config
        else:
            self.roi_config = load_roi_config(roi_config)

        # Ensure parent directory exists if ultralytics auto-downloads yolov8n.pt
        if not self.model_path.exists():
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            model_arg = str(self.model_path)
        else:
            model_arg = str(self.model_path)

        self.model = YOLO(model_arg, task="detect")
        self._is_onnx = self.model_path.suffix.lower() == ".onnx"
        # Default ONNX inference to CPU so Ultralytics does not try to auto-install onnxruntime-gpu on edge devices
        self.device = "cpu" if (device is None and self._is_onnx) else device

    def reload_roi(self, roi_path: str | Path = DEFAULT_ROI_PATH) -> None:
        """Hot-reload ROI polygons from JSON."""
        self.roi_config = load_roi_config(roi_path)

    @staticmethod
    def assign_lane(
        bottom_center: Tuple[float, float],
        polygons: Dict[str, np.ndarray],
    ) -> Optional[str]:
        """Assign a vehicle bottom-center point (x, y) to one of the 4 lane ROIs.

        If a point lies inside multiple overlapping polygons, selects the polygon
        with the largest positive signed distance to its boundary.
        """
        best_lane: Optional[str] = None
        best_dist = -1.0
        pt = (float(bottom_center[0]), float(bottom_center[1]))
        for lane in LANE_ORDER:
            poly = polygons[lane]
            dist = cv2.pointPolygonTest(poly, pt, measureDist=True)
            if dist >= 0.0 and dist > best_dist:
                best_dist = dist
                best_lane = lane
        return best_lane

    def detect(self, frame_bgr: np.ndarray) -> DetectionResult:
        """Run YOLOv8n on a single BGR CCTV frame and count vehicles in N/S/E/W ROIs."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Empty frame passed to VehicleLaneDetector.detect()")

        height, width = frame_bgr.shape[:2]
        polygons = self.roi_config.scaled_polygons(width, height)

        t0 = time.perf_counter()
        predict_kwargs = dict(
            source=frame_bgr,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            classes=self._class_id_list,
            agnostic_nms=True,
            verbose=False,
        )
        if self.device is not None:
            predict_kwargs["device"] = self.device

        results = self.model.predict(**predict_kwargs)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        counts_dict: Dict[str, int] = {lane: 0 for lane in LANE_ORDER}
        detections: List[VehicleDetection] = []

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            xyxy_arr = boxes.xyxy.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            conf_arr = boxes.conf.cpu().numpy()

            for box, cls_id, conf in zip(xyxy_arr, cls_arr, conf_arr):
                if int(cls_id) not in self.vehicle_classes:
                    continue
                x1, y1, x2, y2 = (
                    int(round(box[0])),
                    int(round(box[1])),
                    int(round(box[2])),
                    int(round(box[3])),
                )
                bc = (0.5 * (x1 + x2), float(y2))
                lane = self.assign_lane(bc, polygons)
                if lane is not None:
                    counts_dict[lane] += 1

                detections.append(
                    VehicleDetection(
                        bbox=(x1, y1, x2, y2),
                        bottom_center=bc,
                        class_id=int(cls_id),
                        class_name=self.vehicle_classes[int(cls_id)],
                        confidence=float(conf),
                        lane=lane,
                    )
                )

        counts = [counts_dict[lane] for lane in LANE_ORDER]
        return DetectionResult(
            counts=counts,
            counts_dict=counts_dict,
            detections=detections,
            inference_ms=inference_ms,
            polygons=polygons,
        )


def draw_detections_basic(frame_bgr: np.ndarray, result: DetectionResult) -> np.ndarray:
    """Quick standalone visualization helper for testing detector.py independently."""
    vis = frame_bgr.copy()
    lane_colors = {
        "N": (255, 180, 0),
        "S": (0, 210, 255),
        "E": (100, 255, 100),
        "W": (255, 100, 220),
    }
    overlay = vis.copy()
    for lane in LANE_ORDER:
        poly = result.polygons[lane]
        color = lane_colors[lane]
        cv2.fillPoly(overlay, [poly], color)
        cv2.polylines(vis, [poly], isClosed=True, color=color, thickness=2)
        cx, cy = np.mean(poly, axis=0).astype(int)
        cv2.putText(
            vis,
            f"{lane}: {result.counts_dict[lane]}",
            (int(cx) - 28, int(cy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    cv2.addWeighted(overlay, 0.18, vis, 0.82, 0.0, vis)

    for det in result.detections:
        x1, y1, x2, y2 = det.bbox
        color = lane_colors.get(det.lane, (180, 180, 180))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        bc_int = (int(round(det.bottom_center[0])), int(round(det.bottom_center[1])))
        cv2.circle(vis, bc_int, 4, (0, 0, 255) if det.lane else (200, 200, 200), -1)
        label = f"{det.class_name} {det.confidence:.2f}"
        if det.lane:
            label += f" [{det.lane}]"
        cv2.putText(
            vis,
            label,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
    return vis


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Test YOLOv8n + ROI detector on an image")
    parser.add_argument("--image", required=True, help="Input CCTV image path")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="YOLOv8 model path (.pt or .onnx)")
    parser.add_argument("--roi", default=str(DEFAULT_ROI_PATH), help="ROI JSON path")
    parser.add_argument("--conf", type=float, default=0.22, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO input resolution")
    parser.add_argument("--out", default="", help="Optional output annotated image path")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    detector = VehicleLaneDetector(
        model_path=args.model,
        roi_config=args.roi,
        conf_threshold=args.conf,
        imgsz=args.imgsz,
    )
    res = detector.detect(img)
    print(f"Counts [N, S, E, W] = {res.counts} | detections={len(res.detections)} | {res.inference_ms:.1f} ms")
    for d in res.detections:
        print(f"  - {d.class_name:5s} conf={d.confidence:.2f} bbox={d.bbox} bc={d.bottom_center} lane={d.lane}")

    if args.out:
        vis = draw_detections_basic(img, res)
        cv2.imwrite(args.out, vis)
        print(f"Saved annotated image to {args.out}")


if __name__ == "__main__":
    _cli()
