"""Real-time OpenCV HUD dashboard for Adaptive Traffic Signal Control.

Renders onto the live CCTV frame + a dedicated bottom telemetry dock (zero road occlusion):
  - YOLOv8n vehicle bounding boxes, class/confidence tags, and bottom-center anchors
  - Semi-transparent 4-direction polygon ROIs (N, S, E, W) with live count badges
  - Visual traffic signal indicator (NS & EW Red/Yellow/Green lamps, elapsed timer, Q-values)
  - Real-time cumulative average waiting vehicles line graph & instantaneous queue curve
  - Live inference latency (YOLO ms, Policy ms) and loop FPS
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Sequence, Tuple

import cv2
import numpy as np

from rl.policy_infer import PolicyStepOutput
from rl.signal_fsm import LIGHT_STATE_NAMES, LightState
from vision.detector import DetectionResult
from vision.roi_config import LANE_ORDER

LANE_COLORS_BGR = {
    "N": (255, 190, 40),   # Cyan-Blue
    "S": (40, 215, 255),   # Amber-Gold
    "E": (90, 240, 110),   # Mint-Green
    "W": (245, 115, 235),  # Magenta-Pink
}


@dataclass
class DashboardStats:
    mode_label: str
    elapsed_sec: float
    total_waiting: int
    cum_mean_waiting: float
    max_waiting: int
    total_switches: int
    yolo_ms: float
    policy_ms: float
    loop_fps: float


class TrafficDashboard:
    """Composites CCTV detections + ROIs + signal state + waiting-queue chart."""

    def __init__(self, history_len: int = 240, dock_height: int = 175) -> None:
        self.dock_height = int(dock_height)
        self.wait_history: Deque[float] = deque(maxlen=history_len)
        self.mean_history: Deque[float] = deque(maxlen=history_len)

    def push_sample(self, total_waiting: float, cum_mean_waiting: float) -> None:
        self.wait_history.append(float(total_waiting))
        self.mean_history.append(float(cum_mean_waiting))

    def render(
        self,
        frame_bgr: np.ndarray,
        det_result: DetectionResult,
        ctrl_out: PolicyStepOutput,
        stats: DashboardStats,
    ) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        vis = frame_bgr.copy()

        # 1. Draw semi-transparent 4-lane ROI polygons
        overlay = vis.copy()
        for lane in LANE_ORDER:
            poly = det_result.polygons[lane]
            color = LANE_COLORS_BGR[lane]
            cv2.fillPoly(overlay, [poly], color)
            cv2.polylines(vis, [poly], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.16, vis, 0.84, 0.0, vis)

        # Lane count pills anchored near each ROI centroid
        for lane in LANE_ORDER:
            poly = det_result.polygons[lane]
            cx, cy = np.mean(poly, axis=0).astype(int)
            color = LANE_COLORS_BGR[lane]
            cnt = det_result.counts_dict[lane]
            label = f"{lane}: {cnt}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            px = max(6, min(w - tw - 16, int(cx) - tw // 2 - 6))
            py = max(th + 10, min(h - 10, int(cy)))
            cv2.rectangle(vis, (px, py - th - 8), (px + tw + 12, py + 6), (20, 22, 26), -1)
            cv2.rectangle(vis, (px, py - th - 8), (px + tw + 12, py + 6), color, 2)
            cv2.putText(vis, label, (px + 6, py - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        # 2. Draw YOLO bounding boxes + bottom-center dots
        for det in det_result.detections:
            x1, y1, x2, y2 = det.bbox
            color = LANE_COLORS_BGR[det.lane] if det.lane else (175, 175, 175)
            thickness = 2 if det.lane else 1
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

            bc_x, bc_y = int(round(det.bottom_center[0])), int(round(det.bottom_center[1]))
            cv2.circle(vis, (bc_x, bc_y), 4, (0, 60, 255) if det.lane else (180, 180, 180), -1)
            cv2.circle(vis, (bc_x, bc_y), 5, (255, 255, 255), 1)

            tag = f"{det.class_name} {det.confidence:.2f}"
            if det.lane:
                tag += f" [{det.lane}]"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
            ty = max(th + 6, y1 - 4)
            cv2.rectangle(vis, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), (18, 20, 24), -1)
            cv2.putText(vis, tag, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)

        # 3. Sleek translucent top status banner
        top_bar = vis.copy()
        cv2.rectangle(top_bar, (0, 0), (w, 42), (16, 18, 24), -1)
        cv2.addWeighted(top_bar, 0.78, vis, 0.22, 0.0, vis)

        is_rl = "RL" in stats.mode_label.upper()
        badge_col = (50, 210, 90) if is_rl else (60, 165, 245)
        cv2.rectangle(vis, (12, 8), (225, 34), badge_col, -1)
        cv2.putText(vis, stats.mode_label, (20, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (15, 18, 20), 2, cv2.LINE_AA)

        header_txt = (
            f"Signal: {LIGHT_STATE_NAMES[ctrl_out.light_state]}  |  "
            f"Time: {stats.elapsed_sec:5.1f}s  |  "
            f"Waiting: {stats.total_waiting} (Avg: {stats.cum_mean_waiting:.2f})  |  "
            f"FPS: {stats.loop_fps:4.1f} (YOLO {stats.yolo_ms:4.1f}ms / Policy {stats.policy_ms:.2f}ms)"
        )
        cv2.putText(vis, header_txt, (242, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (238, 242, 248), 1, cv2.LINE_AA)

        # 4. Bottom telemetry dock (Signal Lamps | Lane Counts & Metrics | Waiting Queue Chart)
        canvas = np.zeros((h + self.dock_height, w, 3), dtype=np.uint8)
        canvas[:h, :w] = vis
        dock = canvas[h:, :]
        dock[:] = (22, 25, 31)
        cv2.line(dock, (0, 0), (w, 0), (65, 72, 86), 2)

        self._draw_signal_panel(dock, 16, 12, 310, self.dock_height - 24, ctrl_out, stats)
        self._draw_counts_panel(dock, 342, 12, 370, self.dock_height - 24, det_result.counts, stats)
        self._draw_graph_panel(dock, 728, 12, w - 744, self.dock_height - 24, stats)

        return canvas

    def _draw_signal_panel(
        self,
        dock: np.ndarray,
        x: int,
        y: int,
        pw: int,
        ph: int,
        ctrl_out: PolicyStepOutput,
        stats: DashboardStats,
    ) -> None:
        cv2.rectangle(dock, (x, y), (x + pw, y + ph), (32, 36, 44), -1)
        cv2.rectangle(dock, (x, y), (x + pw, y + ph), (62, 68, 82), 1)
        cv2.putText(dock, "TRAFFIC SIGNAL STATE", (x + 12, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 200, 215), 1, cv2.LINE_AA)

        st = ctrl_out.light_state
        ns_state = "G" if st == LightState.NS_GREEN else ("Y" if st == LightState.NS_YELLOW else "R")
        ew_state = "G" if st == LightState.EW_GREEN else ("Y" if st == LightState.EW_YELLOW else "R")

        self._draw_lamp_group(dock, x + 20, y + 30, "N-S", ns_state)
        self._draw_lamp_group(dock, x + 98, y + 30, "E-W", ew_state)

        # Phase timer + red-queue anti-starvation timer + Q-values
        tx = x + 174
        cv2.putText(dock, f"Phase: {'N-S' if ctrl_out.current_phase == 0 else 'E-W'}", (tx, y + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)
        status_txt = "YELLOW BUF" if ctrl_out.in_yellow else f"Green: {ctrl_out.phase_elapsed_time:4.1f}s"
        status_col = (50, 220, 255) if ctrl_out.in_yellow else (110, 240, 130)
        cv2.putText(dock, status_txt, (tx, y + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.46, status_col, 1, cv2.LINE_AA)

        rw_col = (70, 110, 255) if ctrl_out.red_queue_wait_time >= 18.0 else (190, 198, 210)
        cv2.putText(dock, f"RedWait: {ctrl_out.red_queue_wait_time:4.1f}s", (tx, y + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.45, rw_col, 1, cv2.LINE_AA)
        cv2.putText(dock, f"Switches: {stats.total_switches}", (tx, y + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 198, 210), 1, cv2.LINE_AA)

        if ctrl_out.q_values is not None:
            q0, q1 = float(ctrl_out.q_values[0]), float(ctrl_out.q_values[1])
            act_txt = "FAIR-SW" if ctrl_out.forced_by_fairness else ("KEEP" if ctrl_out.action == 0 else "SWITCH")
            cv2.putText(dock, f"Act: {act_txt}", (tx, y + 127), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 215, 90), 1, cv2.LINE_AA)
            cv2.putText(dock, f"Q:[{q0:.1f},{q1:.1f}]", (tx, y + 144), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (165, 175, 190), 1, cv2.LINE_AA)
        else:
            cv2.putText(dock, "Fixed Timer", (tx, y + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 185, 255), 1, cv2.LINE_AA)

    @staticmethod
    def _draw_lamp_group(dock: np.ndarray, x: int, y: int, title: str, active: str) -> None:
        cv2.rectangle(dock, (x, y), (x + 56, y + 90), (14, 16, 20), -1)
        cv2.rectangle(dock, (x, y), (x + 56, y + 90), (75, 80, 92), 1)
        lamps = [
            ("R", (0, 0, 245), (25, 25, 70), y + 18),
            ("Y", (0, 220, 255), (25, 60, 70), y + 45),
            ("G", (40, 245, 70), (20, 65, 25), y + 72),
        ]
        for code, on_col, off_col, cy in lamps:
            col = on_col if active == code else off_col
            cv2.circle(dock, (x + 28, cy), 10, col, -1, cv2.LINE_AA)
            if active == code:
                cv2.circle(dock, (x + 28, cy), 11, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(dock, title, (x + 12, y + 109), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 225, 235), 1, cv2.LINE_AA)

    @staticmethod
    def _draw_counts_panel(
        dock: np.ndarray,
        x: int,
        y: int,
        pw: int,
        ph: int,
        counts: Sequence[int],
        stats: DashboardStats,
    ) -> None:
        cv2.rectangle(dock, (x, y), (x + pw, y + ph), (32, 36, 44), -1)
        cv2.rectangle(dock, (x, y), (x + pw, y + ph), (62, 68, 82), 1)
        cv2.putText(dock, "LANE QUEUES (YOLOv8n + ROI)", (x + 12, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 200, 215), 1, cv2.LINE_AA)

        bar_x = x + 44
        bar_max_w = 148
        max_cap = 8.0
        for idx, lane in enumerate(LANE_ORDER):
            cy = y + 46 + idx * 25
            cnt = int(counts[idx])
            col = LANE_COLORS_BGR[lane]
            cv2.putText(dock, lane, (x + 16, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
            cv2.rectangle(dock, (bar_x, cy - 9), (bar_x + bar_max_w, cy + 7), (48, 52, 62), -1)
            fill_w = int(min(cnt / max_cap, 1.0) * bar_max_w)
            if fill_w > 0:
                cv2.rectangle(dock, (bar_x, cy - 9), (bar_x + fill_w, cy + 7), col, -1)
            cv2.putText(dock, f"{cnt}", (bar_x + bar_max_w + 10, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 245, 250), 1, cv2.LINE_AA)

        # Right-side KPI summary
        kx = x + 226
        cv2.line(dock, (kx - 10, y + 32), (kx - 10, y + ph - 12), (55, 62, 74), 1)
        kpis = [
            ("Total Now", f"{stats.total_waiting}", (255, 255, 255)),
            ("Cum Mean", f"{stats.cum_mean_waiting:.2f}", (255, 230, 70)),
            ("Peak Wait", f"{stats.max_waiting}", (90, 175, 255)),
            ("Loop FPS", f"{stats.loop_fps:.1f}", (110, 240, 140)),
        ]
        for i, (k, v, col) in enumerate(kpis):
            ky = y + 52 + i * 26
            cv2.putText(dock, k, (kx, ky), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 180, 195), 1, cv2.LINE_AA)
            cv2.putText(dock, v, (kx + 78, ky), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)

    def _draw_graph_panel(
        self,
        dock: np.ndarray,
        x: int,
        y: int,
        pw: int,
        ph: int,
        stats: DashboardStats,
    ) -> None:
        cv2.rectangle(dock, (x, y), (x + pw, y + ph), (32, 36, 44), -1)
        cv2.rectangle(dock, (x, y), (x + pw, y + ph), (62, 68, 82), 1)
        cv2.putText(
            dock,
            "WAITING VEHICLES (Cyan: Cum Avg | Amber: Instant)",
            (x + 12, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (195, 205, 220),
            1,
            cv2.LINE_AA,
        )

        gx0, gy0 = x + 42, y + 30
        gx1, gy1 = x + pw - 14, y + ph - 16
        gw = max(10, gx1 - gx0)
        gh = max(10, gy1 - gy0)
        cv2.rectangle(dock, (gx0, gy0), (gx1, gy1), (20, 23, 29), -1)

        all_vals = list(self.wait_history) + list(self.mean_history)
        y_max = max(8.0, float(max(all_vals)) * 1.15) if all_vals else 10.0

        # Horizontal grid lines & Y axis labels
        for frac in (0.0, 0.5, 1.0):
            yy = int(gy1 - frac * gh)
            cv2.line(dock, (gx0, yy), (gx1, yy), (45, 50, 62), 1)
            val = frac * y_max
            cv2.putText(dock, f"{val:4.1f}", (x + 4, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 160, 175), 1, cv2.LINE_AA)

        def _plot_series(series: Deque[float], color: Tuple[int, int, int], thickness: int) -> None:
            n = len(series)
            if n < 2:
                return
            pts = []
            for idx, v in enumerate(series):
                px = int(gx0 + (idx / max(n - 1, 1)) * gw)
                py = int(gy1 - min(max(v / y_max, 0.0), 1.0) * gh)
                pts.append([px, py])
            cv2.polylines(dock, [np.array(pts, dtype=np.int32)], False, color, thickness, cv2.LINE_AA)

        _plot_series(self.wait_history, (70, 180, 245), 1)
        _plot_series(self.mean_history, (255, 230, 70), 2)

        # Latest cumulative average callout
        cv2.putText(
            dock,
            f"Avg: {stats.cum_mean_waiting:.2f}",
            (gx1 - 84, gy0 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 230, 70),
            1,
            cv2.LINE_AA,
        )
