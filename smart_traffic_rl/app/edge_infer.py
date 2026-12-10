"""Standalone edge-deployment inference runner (TOPST board ready).

ZERO dependency on Gazebo Sim, ROS 2 (`rclpy`), Gymnasium, PyTorch, or Stable-Baselines3
when paired with `models/yolov8n.onnx` + `models/policy.onnx` (ONNX Runtime only).

Example (TOPST board / camera / video file):
    python -m app.edge_infer --source /dev/video0 --yolo-model models/yolov8n.onnx --onnx-policy models/policy.onnx
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import cv2

from app.dashboard import DashboardStats, TrafficDashboard
from rl.policy_infer import DEFAULT_ONNX_PATH, OnnxTrafficPolicy, TrafficPolicyController
from rl.signal_fsm import LIGHT_STATE_NAMES, LightState, SignalConfig
from vision.detector import DEFAULT_MODEL_PATH, VehicleLaneDetector
from vision.roi_config import DEFAULT_ROI_PATH


def on_signal_change_hook(new_state: LightState) -> None:
    """Hardware actuation hook (replace with TOPST GPIO / UART / CAN signal driver)."""
    print(f"[TOPST GPIO HOOK] Traffic signal -> {LIGHT_STATE_NAMES[new_state]} (code={int(new_state)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Edge Inference Runner (TOPST ready)")
    parser.add_argument("--source", default="0", help="OpenCV video source (camera index '0', RTSP URL, or video/image path)")
    parser.add_argument("--yolo-model", default=str(DEFAULT_MODEL_PATH), help="YOLOv8n model (.onnx recommended on TOPST, or .pt)")
    parser.add_argument("--onnx-policy", default=str(DEFAULT_ONNX_PATH), help="Exported DQN policy.onnx")
    parser.add_argument("--roi-config", default=str(DEFAULT_ROI_PATH), help="4-lane polygon ROI JSON")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference size (640 recommended on edge)")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV display window")
    args = parser.parse_args()

    detector = VehicleLaneDetector(
        model_path=args.yolo_model,
        roi_config=args.roi_config,
        conf_threshold=args.conf,
        imgsz=args.imgsz,
    )
    policy = OnnxTrafficPolicy(onnx_path=args.onnx_policy)
    controller = TrafficPolicyController(policy=policy, config=SignalConfig(), decision_interval=1.0)
    dashboard = TrafficDashboard()

    src: int | str = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {args.source}")

    prev_t = time.perf_counter()
    start_t = prev_t
    last_state: Optional[LightState] = None
    frame_idx = 0
    wait_sum = 0.0
    max_wait = 0
    fps_ema = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.perf_counter()
            dt = max(1e-3, min(now - prev_t, 1.0))
            prev_t = now

            det_res = detector.detect(frame)
            ctrl_out = controller.update(det_res.counts, dt)

            if ctrl_out.light_state != last_state:
                on_signal_change_hook(ctrl_out.light_state)
                last_state = ctrl_out.light_state

            frame_idx += 1
            total_w = sum(det_res.counts)
            wait_sum += float(total_w)
            max_wait = max(max_wait, total_w)
            cum_mean = wait_sum / float(frame_idx)
            fps_ema = (1.0 / dt) if frame_idx == 1 else (0.85 * fps_ema + 0.15 / dt)
            dashboard.push_sample(total_w, cum_mean)

            if not args.headless:
                stats = DashboardStats(
                    mode_label="EDGE RL (ONNX)",
                    elapsed_sec=now - start_t,
                    total_waiting=total_w,
                    cum_mean_waiting=cum_mean,
                    max_waiting=max_wait,
                    total_switches=controller.fsm.total_switches,
                    yolo_ms=det_res.inference_ms,
                    policy_ms=ctrl_out.policy_ms,
                    loop_fps=fps_ema,
                )
                hud = dashboard.render(frame, det_res, ctrl_out, stats)
                cv2.imshow("TOPST Edge Traffic Controller", hud)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
