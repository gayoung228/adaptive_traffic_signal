"""Compare Fixed-Timer vs RL-DQN closed-loop evaluation metrics side by side.

Usage:
  1) Compare two previously saved JSON files:
     python -m app.compare_modes --fixed fixed.json --rl rl.json

  2) Run back-to-back live Gazebo evaluations (requires sim/launch_sim.sh running):
     python -m app.compare_modes --run-live --duration 60 --headless
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict


def print_comparison(fixed: Dict, rl: Dict) -> None:
    fw = float(fixed["mean_waiting_vehicles"])
    rw = float(rl["mean_waiting_vehicles"])
    reduction = (fw - rw) / max(fw, 1e-6) * 100.0

    print("\n" + "=" * 74)
    print(" LIVE GAZEBO + YOLOv8n COMPARISON: FIXED-TIMER vs RL-DQN")
    print("=" * 74)
    print(f"{'Metric':<28} | {'Fixed-Timer':>18} | {'RL-DQN':>18}")
    print("-" * 74)
    print(f"{'Controller':<28} | {fixed['policy_name']:>18} | {rl['policy_name']:>18}")
    print(f"{'Duration (s)':<28} | {fixed['duration_sec']:>18.1f} | {rl['duration_sec']:>18.1f}")
    print(f"{'Mean Waiting Vehicles':<28} | {fw:>18.3f} | {rw:>18.3f}")
    print(f"{'Peak Waiting Vehicles':<28} | {fixed['max_waiting_vehicles']:>18d} | {rl['max_waiting_vehicles']:>18d}")
    print(f"{'Total Signal Switches':<28} | {fixed['total_switches']:>18d} | {rl['total_switches']:>18d}")
    print(f"{'Avg YOLO Latency (ms)':<28} | {fixed['avg_yolo_ms']:>18.1f} | {rl['avg_yolo_ms']:>18.1f}")
    print(f"{'Avg Policy Latency (ms)':<28} | {fixed['avg_policy_ms']:>18.3f} | {rl['avg_policy_ms']:>18.3f}")
    print(f"{'Avg Closed-Loop FPS':<28} | {fixed['avg_loop_fps']:>18.1f} | {rl['avg_loop_fps']:>18.1f}")
    print("-" * 74)
    print(f"  Queue Reduction (RL vs Fixed): {reduction:+.1f}%  ({fw:.2f} -> {rw:.2f} avg waiting vehicles)")
    print("=" * 74)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Fixed-Timer vs RL-DQN performance")
    parser.add_argument("--fixed", default="", help="Path to Fixed mode metrics JSON")
    parser.add_argument("--rl", default="", help="Path to RL mode metrics JSON")
    parser.add_argument("--run-live", action="store_true", help="Run back-to-back live Gazebo demos")
    parser.add_argument("--duration", type=float, default=60.0, help="Seconds per live run")
    parser.add_argument("--fixed-green", type=float, default=20.0, help="Fixed-timer green duration (s)")
    parser.add_argument("--backend", choices=["onnx", "sb3"], default="onnx", help="RL backend")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window")
    parser.add_argument("--out-dir", default="models/eval_runs", help="Directory for metrics & snapshots")
    args = parser.parse_args()

    if args.run_live:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fixed_json = out_dir / "metrics_fixed.json"
        rl_json = out_dir / "metrics_rl.json"

        common = [
            sys.executable, "-m", "app.run_demo",
            "--duration", str(args.duration),
            "--reset-sim",
        ]
        if args.headless:
            common.append("--headless")

        print(f"\n[compare] Step 1/2: Running FIXED baseline ({args.duration:.0f}s)...")
        subprocess.run(
            common + [
                "--mode", "fixed",
                "--fixed-green", str(args.fixed_green),
                "--metrics-out", str(fixed_json),
                "--save-snapshot", str(out_dir / "hud_fixed.png"),
            ],
            check=True,
        )

        print(f"\n[compare] Step 2/2: Running RL ({args.backend}) controller ({args.duration:.0f}s)...")
        subprocess.run(
            common + [
                "--mode", "rl",
                "--backend", args.backend,
                "--metrics-out", str(rl_json),
                "--save-snapshot", str(out_dir / "hud_rl.png"),
            ],
            check=True,
        )

        fixed_data = json.loads(fixed_json.read_text(encoding="utf-8"))
        rl_data = json.loads(rl_json.read_text(encoding="utf-8"))
        print_comparison(fixed_data, rl_data)
    else:
        if not args.fixed or not args.rl:
            parser.error("Provide both --fixed and --rl JSON paths, or pass --run-live.")
        fixed_data = json.loads(Path(args.fixed).read_text(encoding="utf-8"))
        rl_data = json.loads(Path(args.rl).read_text(encoding="utf-8"))
        print_comparison(fixed_data, rl_data)


if __name__ == "__main__":
    main()
