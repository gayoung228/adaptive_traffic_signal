"""Interactive OpenCV polygon ROI calibration utility for N, S, E, W lanes.

Usage:
  1) From a saved CCTV snapshot:
     python -m vision.roi_calibrator --image cctv_snapshot.png
  2) From live ROS 2 CCTV topic:
     python -m vision.roi_calibrator --ros-topic /cctv/image_raw

Controls:
  Left Click : Add vertex to current lane polygon
  n          : Confirm current lane polygon & move to next lane (N -> S -> E -> W)
  r          : Reset current lane polygon
  z          : Undo last vertex
  s          : Save all 4 polygons to vision/roi_config.json
  q / ESC    : Quit without saving
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .roi_config import DEFAULT_ROI_PATH, LANE_ORDER, load_roi_config, save_roi_config

LANE_COLORS = {
    "N": (255, 180, 0),
    "S": (0, 210, 255),
    "E": (100, 255, 100),
    "W": (255, 100, 220),
}


def grab_ros_frame(topic: str, timeout_sec: float = 10.0) -> np.ndarray:
    """Capture one BGR frame from a ROS 2 sensor_msgs/Image topic."""
    import time
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge

    bridge = CvBridge()
    captured: List[np.ndarray] = []

    class _Grabber(Node):
        def __init__(self) -> None:
            super().__init__("roi_calibrator_grabber")
            self.create_subscription(Image, topic, self._cb, 10)

        def _cb(self, msg: Image) -> None:
            if not captured:
                captured.append(bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8"))

    rclpy.init()
    node = _Grabber()
    t0 = time.time()
    try:
        while not captured and (time.time() - t0) < timeout_sec:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    if not captured:
        raise TimeoutError(f"Timed out waiting for image on ROS 2 topic '{topic}'")
    return captured[0]


def run_calibrator(frame: np.ndarray, output_path: Path) -> None:
    h, w = frame.shape[:2]
    polygons: Dict[str, List[Tuple[int, int]]] = {lane: [] for lane in LANE_ORDER}

    if output_path.exists():
        try:
            existing = load_roi_config(output_path)
            scaled = existing.scaled_polygons(w, h)
            for lane in LANE_ORDER:
                polygons[lane] = [(int(p[0]), int(p[1])) for p in scaled[lane].tolist()]
            print(f"Loaded existing ROI config from {output_path}")
        except Exception as exc:
            print(f"Warning: could not load existing ROI ({exc}); starting fresh.")

    active_idx = 0
    window_name = "ROI Calibrator (Left-Click: add | n: next | r: reset | z: undo | s: save | q: quit)"

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            lane = LANE_ORDER[active_idx]
            polygons[lane].append((x, y))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        vis = frame.copy()
        active_lane = LANE_ORDER[active_idx]

        for lane in LANE_ORDER:
            pts = polygons[lane]
            color = LANE_COLORS[lane]
            thickness = 3 if lane == active_lane else 2
            if len(pts) >= 3:
                arr = np.array(pts, dtype=np.int32)
                overlay = vis.copy()
                cv2.fillPoly(overlay, [arr], color)
                cv2.addWeighted(overlay, 0.22 if lane == active_lane else 0.12, vis, 0.78 if lane == active_lane else 0.88, 0.0, vis)
                cv2.polylines(vis, [arr], True, color, thickness)
                cx, cy = np.mean(arr, axis=0).astype(int)
                cv2.putText(vis, lane, (int(cx) - 8, int(cy) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            elif len(pts) >= 2:
                cv2.polylines(vis, [np.array(pts, dtype=np.int32)], False, color, thickness)
            for p in pts:
                cv2.circle(vis, p, 5, color, -1)

        banner = f"Active Lane: [{active_lane}] ({len(polygons[active_lane])} pts) | [n] Next  [r] Reset  [z] Undo  [s] Save  [q] Quit"
        cv2.rectangle(vis, (0, 0), (w, 38), (20, 20, 20), -1)
        cv2.putText(vis, banner, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow(window_name, vis)
        key = cv2.waitKey(30) & 0xFF

        if key in (ord("q"), 27):
            break
        elif key == ord("n"):
            active_idx = (active_idx + 1) % len(LANE_ORDER)
        elif key == ord("r"):
            polygons[active_lane] = []
        elif key == ord("z"):
            if polygons[active_lane]:
                polygons[active_lane].pop()
        elif key == ord("s"):
            missing = [l for l in LANE_ORDER if len(polygons[l]) < 3]
            if missing:
                print(f"Cannot save: lanes {missing} have fewer than 3 vertices.")
            else:
                save_roi_config(polygons, image_size=(w, h), path=output_path)
                print(f"Saved calibrated ROIs to {output_path}")

    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 4-lane ROI polygon calibrator")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="Path to a saved CCTV image")
    src.add_argument("--ros-topic", help="Live ROS 2 Image topic (e.g. /cctv/image_raw)")
    parser.add_argument("--output", default=str(DEFAULT_ROI_PATH), help="Output ROI JSON path")
    args = parser.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
    else:
        frame = grab_ros_frame(args.ros_topic)

    run_calibrator(frame, Path(args.output))


if __name__ == "__main__":
    main()
