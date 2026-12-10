"""Real-time closed-loop Gazebo Sim + YOLOv8n + DQN Traffic Signal Demo.

Closed-loop pipeline:
  Gazebo CCTV (/cctv/image_raw)
    -> YOLOv8n + 4-way Polygon ROI Counter (vision/detector.py)
    -> Trained DQN Policy (ONNX Runtime or SB3) or Fixed-Timer (rl/policy_infer.py)
    -> Gazebo Traffic Light Command (/traffic_light/cmd)
    -> OpenCV Dashboard HUD (app/dashboard.py)

NOTE: Never reads Ground Truth vehicle coordinates from the simulator!
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Int32
from std_srvs.srv import Trigger

from app.dashboard import DashboardStats, TrafficDashboard
from rl.policy_infer import (
    DEFAULT_ONNX_PATH,
    DEFAULT_SB3_PATH,
    FixedTimerPolicy,
    OnnxTrafficPolicy,
    SB3TrafficPolicy,
    TrafficPolicyController,
)
from rl.signal_fsm import SignalConfig
from vision.detector import DEFAULT_MODEL_PATH, VehicleLaneDetector
from vision.roi_config import DEFAULT_ROI_PATH, LANE_ORDER


class ClosedLoopTrafficNode(Node):
    """ROS 2 node executing the live CCTV -> YOLOv8n -> Policy -> Signal loop."""

    def __init__(self, image_topic: str = "/cctv/image_raw", cmd_topic: str = "/traffic_light/cmd") -> None:
        super().__init__("smart_traffic_demo")
        self.bridge = CvBridge()
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_time: float = 0.0
        self._frame_seq: int = 0

        self.img_sub = self.create_subscription(Image, image_topic, self._on_image, 5)
        self.cmd_pub = self.create_publisher(Int32, cmd_topic, 10)
        self.reset_client = self.create_client(Trigger, "/sim/reset_traffic")

    def _on_image(self, msg: Image) -> None:
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().error(f"cv_bridge conversion failed: {exc}")
            return
        with self._lock:
            self._latest_frame = frame
            self._latest_frame_time = time.perf_counter()
            self._frame_seq += 1

    def get_latest_frame(self, last_seq: int) -> tuple[Optional[np.ndarray], int]:
        with self._lock:
            if self._latest_frame is None or self._frame_seq == last_seq:
                return None, last_seq
            return self._latest_frame.copy(), self._frame_seq

    def publish_light_state(self, light_state_int: int) -> None:
        msg = Int32()
        msg.data = int(light_state_int)
        self.cmd_pub.publish(msg)

    def reset_simulator_traffic(self, timeout_sec: float = 5.0) -> bool:
        if not self.reset_client.wait_for_service(timeout_sec=timeout_sec):
            self.get_logger().warning("/sim/reset_traffic service unavailable; continuing without reset.")
            return False
        future = self.reset_client.call_async(Trigger.Request())
        t0 = time.perf_counter()
        while not future.done() and (time.perf_counter() - t0) < timeout_sec:
            rclpy.spin_once(self, timeout_sec=0.05)
        if future.done() and future.result() is not None:
            res = future.result()
            self.get_logger().info(f"Simulator reset: {res.message}")
            return bool(res.success)
        return False


def build_policy(args: argparse.Namespace, signal_cfg: SignalConfig):
    if args.mode == "fixed":
        return FixedTimerPolicy(green_duration=args.fixed_green, config=signal_cfg)
    if args.backend == "onnx":
        return OnnxTrafficPolicy(onnx_path=args.onnx_model)
    return SB3TrafficPolicy(model_path=args.sb3_model)


def run_demo(args: argparse.Namespace) -> Dict[str, object]:
    signal_cfg = SignalConfig(
        min_green_time=args.min_green,
        yellow_time=args.yellow_time,
        max_red_wait_time=args.max_red_wait,
        enforce_max_red_wait=(args.mode == "rl"),
    )
    policy = build_policy(args, signal_cfg)
    controller = TrafficPolicyController(
        policy=policy,
        config=signal_cfg,
        decision_interval=args.decision_interval,
    )
    detector = VehicleLaneDetector(
        model_path=args.yolo_model,
        roi_config=args.roi_config,
        conf_threshold=args.conf,
        imgsz=args.imgsz,
        device=args.device,
    )
    # Warm up YOLO once so initial CUDA/JIT compile does not skew live FPS metrics
    detector.detect(np.zeros((720, 1280, 3), dtype=np.uint8))
    dashboard = TrafficDashboard()

    rclpy.init()
    node = ClosedLoopTrafficNode(image_topic=args.image_topic, cmd_topic=args.cmd_topic)

    # Wait briefly for ROS 2 DDS discovery, reset signal to NS_GREEN, then optionally reset traffic
    time.sleep(0.4)
    node.publish_light_state(int(controller.fsm.light_state))
    if args.reset_sim:
        node.reset_simulator_traffic()
        node.publish_light_state(int(controller.fsm.light_state))
        time.sleep(0.5)

    print(
        f"[run_demo] Mode={args.mode} ({policy.name}) | YOLO={args.yolo_model} (imgsz={args.imgsz}, conf={args.conf}) "
        f"| waiting for {args.image_topic} ..."
    )

    video_writer: Optional[cv2.VideoWriter] = None
    window_name = f"Smart Traffic RL Control - {policy.name}"
    if not args.headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 895)

    last_seq = 0
    start_time: Optional[float] = None
    prev_tick: Optional[float] = None
    frame_count = 0
    total_wait_sum = 0.0
    lane_sums = np.zeros(4, dtype=np.float64)
    max_waiting = 0
    yolo_ms_list: List[float] = []
    policy_ms_list: List[float] = []
    fps_ema = 0.0
    saved_snapshot = False
    last_published_state = -1

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            frame, new_seq = node.get_latest_frame(last_seq)
            if frame is None:
                if start_time is not None and args.duration > 0 and (time.perf_counter() - start_time) >= args.duration:
                    break
                if not args.headless:
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break
                continue

            now = time.perf_counter()
            if start_time is None:
                start_time = now
                prev_tick = now
                print("[run_demo] First CCTV frame received! Running closed-loop control...")

            dt = max(1e-3, min(now - (prev_tick or now), 1.0))
            prev_tick = now
            last_seq = new_seq
            elapsed = now - start_time

            # 1. Vision: Image-only YOLOv8n vehicle detection + polygon ROI counting
            det_res = detector.detect(frame)

            # 2. RL / Fixed Policy + Safety FSM (min_green + yellow buffer)
            ctrl_out = controller.update(det_res.counts, dt)

            # 3. Actuate Gazebo traffic light via ROS 2 topic
            cur_state_int = int(ctrl_out.light_state)
            if cur_state_int != last_published_state or frame_count % 10 == 0:
                node.publish_light_state(cur_state_int)
                last_published_state = cur_state_int

            # 4. Accumulate evaluation metrics
            frame_count += 1
            total_waiting = int(sum(det_res.counts))
            total_wait_sum += float(total_waiting)
            lane_sums += np.asarray(det_res.counts, dtype=np.float64)
            max_waiting = max(max_waiting, total_waiting)
            cum_mean_waiting = total_wait_sum / float(frame_count)
            yolo_ms_list.append(det_res.inference_ms)
            policy_ms_list.append(ctrl_out.policy_ms)

            inst_fps = 1.0 / dt
            fps_ema = inst_fps if frame_count == 1 else (0.85 * fps_ema + 0.15 * inst_fps)
            dashboard.push_sample(total_waiting, cum_mean_waiting)

            stats = DashboardStats(
                mode_label=policy.name,
                elapsed_sec=elapsed,
                total_waiting=total_waiting,
                cum_mean_waiting=cum_mean_waiting,
                max_waiting=max_waiting,
                total_switches=controller.fsm.total_switches,
                yolo_ms=det_res.inference_ms,
                policy_ms=ctrl_out.policy_ms,
                loop_fps=fps_ema,
            )

            # 5. Render OpenCV dashboard HUD
            hud = dashboard.render(frame, det_res, ctrl_out, stats)

            if args.save_video:
                if video_writer is None:
                    Path(args.save_video).parent.mkdir(parents=True, exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    video_writer = cv2.VideoWriter(args.save_video, fourcc, 12.0, (hud.shape[1], hud.shape[0]))
                video_writer.write(hud)

            if args.save_snapshot and (not saved_snapshot) and elapsed >= max(8.0, args.duration * 0.45):
                Path(args.save_snapshot).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(args.save_snapshot, hud)
                saved_snapshot = True
                print(f"[run_demo] Saved HUD snapshot to {args.save_snapshot}")

            if not args.headless:
                cv2.imshow(window_name, hud)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            if frame_count % 30 == 0:
                print(
                    f"  t={elapsed:5.1f}s | counts={det_res.counts} | wait={total_waiting:2d} "
                    f"| avg_wait={cum_mean_waiting:.2f} | state={ctrl_out.light_state.name:<9s} "
                    f"| FPS={fps_ema:4.1f} (YOLO {det_res.inference_ms:.1f}ms)"
                )

            if args.duration > 0 and elapsed >= args.duration:
                if args.save_snapshot and not saved_snapshot:
                    Path(args.save_snapshot).parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(args.save_snapshot, hud)
                    saved_snapshot = True
                break
    except KeyboardInterrupt:
        pass
    finally:
        if video_writer is not None:
            video_writer.release()
        if not args.headless:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    elapsed_total = (time.perf_counter() - start_time) if start_time is not None else 0.0
    mean_wait = (total_wait_sum / float(frame_count)) if frame_count > 0 else 0.0
    lane_means = (lane_sums / max(frame_count, 1)).tolist()
    summary = {
        "mode": args.mode,
        "policy_name": policy.name,
        "backend": args.backend if args.mode == "rl" else "fixed_timer",
        "duration_sec": round(elapsed_total, 2),
        "frames": frame_count,
        "mean_waiting_vehicles": round(mean_wait, 3),
        "max_waiting_vehicles": int(max_waiting),
        "lane_mean_waiting": {lane: round(val, 3) for lane, val in zip(LANE_ORDER, lane_means)},
        "total_switches": int(controller.fsm.total_switches),
        "avg_yolo_ms": round(float(np.mean(yolo_ms_list)) if yolo_ms_list else 0.0, 2),
        "avg_policy_ms": round(float(np.mean(policy_ms_list)) if policy_ms_list else 0.0, 3),
        "avg_loop_fps": round(frame_count / max(elapsed_total, 1e-6), 2),
    }

    print("\n" + "=" * 68)
    print(f" EVALUATION SUMMARY  [{summary['policy_name']}]")
    print("=" * 68)
    print(f"  Duration / Frames      : {summary['duration_sec']:.1f}s / {summary['frames']} frames")
    print(f"  Mean Waiting Vehicles  : {summary['mean_waiting_vehicles']:.3f}  (Peak: {summary['max_waiting_vehicles']})")
    print(f"  Per-Lane Mean [N,S,E,W]: {summary['lane_mean_waiting']}")
    print(f"  Total Signal Switches  : {summary['total_switches']}")
    print(f"  Inference Speed        : YOLO {summary['avg_yolo_ms']:.1f} ms | Policy {summary['avg_policy_ms']:.3f} ms | Loop {summary['avg_loop_fps']:.1f} FPS")
    print("=" * 68)

    if args.metrics_out:
        out_p = Path(args.metrics_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[run_demo] Metrics written to {out_p}")

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Real-time Gazebo CCTV + YOLOv8n + DQN Traffic Control Demo")
    parser.add_argument("--mode", choices=["rl", "fixed"], default="rl", help="Signal controller mode")
    parser.add_argument("--backend", choices=["onnx", "sb3"], default="onnx", help="RL inference backend (onnx recommended for TOPST)")
    parser.add_argument("--fixed-green", type=float, default=20.0, help="Fixed-timer green duration (s) when --mode fixed")
    parser.add_argument("--min-green", type=float, default=5.0, help="Minimum green duration constraint (s)")
    parser.add_argument("--yellow-time", type=float, default=2.0, help="Yellow clearance buffer duration (s)")
    parser.add_argument("--max-red-wait", type=float, default=25.0, help="Anti-starvation max red-queue wait cap (s)")
    parser.add_argument("--decision-interval", type=float, default=1.0, help="Policy decision period (s)")
    parser.add_argument("--onnx-model", default=str(DEFAULT_ONNX_PATH), help="Path to exported policy.onnx")
    parser.add_argument("--sb3-model", default=str(DEFAULT_SB3_PATH), help="Path to SB3 dqn_traffic.zip")
    parser.add_argument("--yolo-model", default=str(DEFAULT_MODEL_PATH), help="Path to YOLOv8n weights (.pt or .onnx)")
    parser.add_argument("--roi-config", default=str(DEFAULT_ROI_PATH), help="Path to 4-lane ROI JSON")
    parser.add_argument("--conf", type=float, default=0.22, help="YOLO confidence threshold")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO inference resolution")
    parser.add_argument("--device", default=None, help="YOLO device (None=auto, 'cpu', '0')")
    parser.add_argument("--image-topic", default="/cctv/image_raw", help="ROS 2 CCTV image topic")
    parser.add_argument("--cmd-topic", default="/traffic_light/cmd", help="ROS 2 traffic light command topic")
    parser.add_argument("--duration", type=float, default=0.0, help="Auto-stop after N seconds (0 = run until quit)")
    parser.add_argument("--reset-sim", action="store_true", help="Call /sim/reset_traffic before starting")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV GUI window (for batch evaluation)")
    parser.add_argument("--save-video", default="", help="Optional MP4 path to record the OpenCV HUD")
    parser.add_argument("--save-snapshot", default="", help="Optional PNG path to save a mid-run HUD screenshot")
    parser.add_argument("--metrics-out", default="", help="Optional JSON path to save evaluation metrics")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_demo(args)


if __name__ == "__main__":
    main()
