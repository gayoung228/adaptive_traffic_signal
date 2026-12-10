#!/usr/bin/env bash
# Launch Gazebo Sim (intersection.sdf) + ros_gz_bridge + traffic light controller + 3D Fuel traffic manager
# Usage:
#   ./sim/launch_sim.sh [--headless] [--scenario asymmetric_ns|balanced|asymmetric_ew|shifting] [--rates N,S,E,W] [--seed 42]
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

HEADLESS=0
SCENARIO="asymmetric_ns"
RATES=""
SEED="42"
POOL_SIZE="28"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --headless) HEADLESS=1; shift ;;
    --scenario) SCENARIO="$2"; shift 2 ;;
    --rates) RATES="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --pool-size) POOL_SIZE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

source /opt/ros/jazzy/setup.bash
if [[ -f "$HOME/smart_traffic_venv/bin/activate" ]]; then
  source "$HOME/smart_traffic_venv/bin/activate"
fi

export PYTHONPATH="$PROJECT_DIR:/opt/ros/jazzy/opt/gz_transport_vendor/lib/python:/opt/ros/jazzy/opt/gz_msgs_vendor/lib/python:$PYTHONPATH"

PIDS=()
cleanup() {
  echo "[launch_sim] Shutting down simulation processes..."
  for pid in "${PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[launch_sim] Starting Gazebo Sim (headless=$HEADLESS)..."
if [[ "$HEADLESS" -eq 1 ]]; then
  gz sim -s -r "$SCRIPT_DIR/intersection.sdf" &
else
  gz sim -r "$SCRIPT_DIR/intersection.sdf" &
fi
PIDS+=($!)
sleep 4

echo "[launch_sim] Starting ros_gz_bridge (/cctv/image_raw, /clock)..."
ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:="$SCRIPT_DIR/bridge_config.yaml" &
PIDS+=($!)
sleep 1

echo "[launch_sim] Starting traffic_light_controller..."
python3 -m sim.traffic_light_controller &
PIDS+=($!)
sleep 1

echo "[launch_sim] Starting traffic_manager (scenario=$SCENARIO, seed=$SEED, pool=$POOL_SIZE)..."
TM_ARGS=(--scenario "$SCENARIO" --seed "$SEED" --pool-size "$POOL_SIZE")
if [[ -n "$RATES" ]]; then
  TM_ARGS+=(--rates "$RATES")
fi
python3 -m sim.traffic_manager "${TM_ARGS[@]}" &
PIDS+=($!)

echo "[launch_sim] Simulation stack running! Press Ctrl+C to stop."
wait
