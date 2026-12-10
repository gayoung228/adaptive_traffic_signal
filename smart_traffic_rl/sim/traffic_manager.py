"""Gazebo Sim 3D Fuel vehicle spawner & traffic flow controller node.

Features:
- Dynamically spawns real 3D Gazebo Fuel vehicle models (SUV, Pickup, Hatchback, etc.)
  so pretrained COCO YOLOv8n recognizes cars/trucks reliably from the virtual CCTV camera.
- Supports symmetric, asymmetric, shifting, and custom per-direction arrival rates.
- Obeys `/traffic_light/state` (red/yellow stop-line queueing, green acceleration & passage)
  with smooth 1D car-following kinematics updated at 20 Hz via batched `set_pose_vector`.
- Provides `/sim/reset_traffic` (std_srvs/Trigger) to reset vehicles & RNG cleanly for fair
  Fixed vs RL A/B comparison runs on identical arrival streams.
"""

from __future__ import annotations

import argparse
import glob
import math
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

# Ensure ROS 2 Jazzy Gazebo Python bindings are discoverable automatically
for _gz_py in sorted(glob.glob("/opt/ros/*/opt/gz_*_vendor/lib/python")):
    if _gz_py not in sys.path:
        sys.path.insert(0, _gz_py)

import gz.transport13 as gzt
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.entity_factory_pb2 import EntityFactory
from gz.msgs10.pose_v_pb2 import Pose_V
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, Int32MultiArray
from std_srvs.srv import Trigger

from rl.fast_env import SCENARIO_PRESETS
from rl.signal_fsm import LightState
from sim.lane_geometry import (
    DESPAWN_DIST,
    FUEL_VEHICLES,
    FuelVehicleSpec,
    LANE_ORDER,
    LANES,
    PARK_POS,
    ROI_END_DIST,
    ROI_START_DIST,
    SPAWN_DIST,
    STOP_LINE_DIST,
    STOP_LINE_MARGIN,
    VEHICLE_ACCEL,
    VEHICLE_DECEL,
    VEHICLE_FREE_SPEED,
    VEHICLE_MIN_GAP,
    WORLD_NAME,
)

STOP_POS_S = -(STOP_LINE_DIST + STOP_LINE_MARGIN)


@dataclass
class PooledVehicle:
    """One spawned 3D Fuel vehicle managed in the active/inactive pool."""

    name: str
    spec: FuelVehicleSpec
    active: bool = False
    lane: Optional[str] = None
    s: float = -SPAWN_DIST
    v: float = 0.0
    park_index: int = 0


class TrafficManagerNode(Node):
    """Spawns 3D Fuel cars and drives 4-way intersection traffic in Gazebo Sim."""

    def __init__(
        self,
        world_name: str = WORLD_NAME,
        pool_size: int = 28,
        scenario: str = "asymmetric_ns",
        custom_rates: Optional[Sequence[float]] = None,
        seed: int = 42,
        update_hz: float = 20.0,
    ) -> None:
        super().__init__("traffic_manager")
        self.world_name = world_name
        self.gz_create_srv = f"/world/{world_name}/create"
        self.gz_pose_srv = f"/world/{world_name}/set_pose_vector"
        self.gz_node = gzt.Node()

        self.scenario = scenario
        self.custom_rates = tuple(float(r) for r in custom_rates) if custom_rates else None
        self.base_seed = int(seed)
        self.rng = np.random.default_rng(self.base_seed)
        self.update_dt = 1.0 / float(update_hz)

        self.light_state: LightState = LightState.NS_GREEN
        self.sim_elapsed: float = 0.0
        self.total_passed: int = 0

        self.pool: List[PooledVehicle] = []
        self.lanes: Dict[str, List[PooledVehicle]] = {lane: [] for lane in LANE_ORDER}

        # ROS 2 interfaces
        self.create_subscription(Int32, "/traffic_light/state", self._on_light_state, 10)
        self.gt_pub = self.create_publisher(Int32MultiArray, "/sim/gt_queue_counts", 10)
        self.reset_srv = self.create_service(Trigger, "/sim/reset_traffic", self._on_reset_srv)

        self._spawn_vehicle_pool(pool_size)
        self._seed_initial_vehicles()
        self._push_all_poses()

        self.create_timer(self.update_dt, self._on_tick)
        self.get_logger().info(
            f"TrafficManager ready: pool={len(self.pool)} Fuel vehicles, "
            f"scenario={self.scenario}, rates={self._current_rates()}, seed={self.base_seed}"
        )

    def _current_rates(self) -> Dict[str, float]:
        if self.custom_rates is not None:
            return {lane: r for lane, r in zip(LANE_ORDER, self.custom_rates)}
        if self.scenario == "shifting":
            block = int(self.sim_elapsed // 60.0) % 2
            vals = (0.25, 0.22, 0.04, 0.04) if block == 0 else (0.04, 0.04, 0.25, 0.22)
            return {lane: r for lane, r in zip(LANE_ORDER, vals)}
        vals = SCENARIO_PRESETS.get(self.scenario, SCENARIO_PRESETS["asymmetric_ns"])
        return {lane: r for lane, r in zip(LANE_ORDER, vals)}

    def _on_light_state(self, msg: Int32) -> None:
        try:
            self.light_state = LightState(int(msg.data))
        except ValueError:
            pass

    def _is_lane_green(self, lane: str) -> bool:
        if lane in ("N", "S"):
            return self.light_state == LightState.NS_GREEN
        return self.light_state == LightState.EW_GREEN

    def _park_xyz(self, index: int) -> Tuple[float, float, float]:
        return (PARK_POS[0] - (index % 8) * 8.0, PARK_POS[1] - (index // 8) * 8.0, PARK_POS[2])

    def _spawn_vehicle_pool(self, pool_size: int) -> None:
        self.get_logger().info(f"Spawning {pool_size} Gazebo Fuel 3D vehicle models...")
        for i in range(pool_size):
            spec = FUEL_VEHICLES[i % len(FUEL_VEHICLES)]
            name = f"veh_{i:02d}_{spec.key}"
            px, py, pz = self._park_xyz(i)

            req = EntityFactory()
            req.name = name
            req.sdf_filename = spec.fuel_uri
            req.pose.position.x = px
            req.pose.position.y = py
            req.pose.position.z = pz
            req.pose.orientation.w = 1.0

            spawned = False
            for attempt in range(3):
                ok, resp = self.gz_node.request(self.gz_create_srv, req, EntityFactory, Boolean, 5000)
                if ok and resp.data:
                    spawned = True
                    break
                time.sleep(0.3)

            if spawned:
                self.pool.append(PooledVehicle(name=name, spec=spec, park_index=i))
            else:
                self.get_logger().warning(f"Could not spawn {name} ({spec.fuel_uri})")

        self.get_logger().info(f"Spawned {len(self.pool)}/{pool_size} vehicles successfully.")

    def _acquire_vehicle(self) -> Optional[PooledVehicle]:
        for v in self.pool:
            if not v.active:
                return v
        return None

    def _seed_initial_vehicles(self) -> None:
        """Place a few initial vehicles on approach lanes so CCTV sees cars immediately."""
        rates = self._current_rates()
        for lane in LANE_ORDER:
            n_init = 2 if rates[lane] >= 0.18 else 1
            for k in range(n_init):
                veh = self._acquire_vehicle()
                if veh is None:
                    return
                veh.active = True
                veh.lane = lane
                veh.s = STOP_POS_S - 2.0 - k * (VEHICLE_MIN_GAP + 2.5)
                veh.v = VEHICLE_FREE_SPEED * 0.5
                self.lanes[lane].append(veh)

    def _on_reset_srv(self, _req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        self.rng = np.random.default_rng(self.base_seed)
        self.sim_elapsed = 0.0
        self.total_passed = 0
        for v in self.pool:
            v.active = False
            v.lane = None
            v.s = -SPAWN_DIST
            v.v = 0.0
        self.lanes = {lane: [] for lane in LANE_ORDER}
        self._seed_initial_vehicles()
        self._push_all_poses()
        resp.success = True
        resp.message = f"Traffic reset (scenario={self.scenario}, seed={self.base_seed})"
        self.get_logger().info(resp.message)
        return resp

    def _on_tick(self) -> None:
        dt = self.update_dt
        rates = self._current_rates()
        self.sim_elapsed += dt

        dirty_vehicles: List[PooledVehicle] = []

        for lane in LANE_ORDER:
            vehicles = self.lanes[lane]
            vehicles.sort(key=lambda x: x.s, reverse=True)
            is_green = self._is_lane_green(lane)

            for idx, veh in enumerate(vehicles):
                target_speed = VEHICLE_FREE_SPEED

                # Stop before stop line on Red or Yellow
                if (not is_green) and (veh.s <= STOP_POS_S + 0.5):
                    dist_to_stop = STOP_POS_S - veh.s
                    if dist_to_stop <= 0.15:
                        target_speed = 0.0
                    else:
                        brake_v = math.sqrt(max(0.0, 2.0 * (VEHICLE_DECEL * 0.75) * dist_to_stop))
                        target_speed = min(target_speed, brake_v)

                # Car-following spacing behind leading vehicle
                if idx > 0:
                    lead = vehicles[idx - 1]
                    min_gap = max(VEHICLE_MIN_GAP, 0.5 * (lead.spec.length_m + veh.spec.length_m) + 2.1)
                    gap = lead.s - veh.s - min_gap
                    if gap <= 0.1:
                        target_speed = 0.0
                    else:
                        follow_v = math.sqrt(max(0.0, 2.0 * (VEHICLE_DECEL * 0.8) * gap))
                        target_speed = min(target_speed, follow_v)

                if veh.v < target_speed:
                    veh.v = min(target_speed, veh.v + VEHICLE_ACCEL * dt)
                else:
                    veh.v = max(target_speed, veh.v - VEHICLE_DECEL * dt)

                new_s = veh.s + veh.v * dt

                # Hard safety clamps
                if (not is_green) and (veh.s <= STOP_POS_S + 0.5) and (new_s > STOP_POS_S):
                    new_s = STOP_POS_S
                    veh.v = 0.0
                if idx > 0:
                    lead = vehicles[idx - 1]
                    min_gap = max(VEHICLE_MIN_GAP, 0.5 * (lead.spec.length_m + veh.spec.length_m) + 2.1)
                    max_s = lead.s - min_gap
                    if new_s > max_s:
                        new_s = max_s
                        veh.v = min(veh.v, lead.v)

                veh.s = new_s

            # Recycle exited vehicles back into the inactive pool
            kept: List[PooledVehicle] = []
            for veh in vehicles:
                if veh.s >= DESPAWN_DIST:
                    veh.active = False
                    veh.lane = None
                    veh.v = 0.0
                    self.total_passed += 1
                    dirty_vehicles.append(veh)
                else:
                    kept.append(veh)
                    dirty_vehicles.append(veh)
            self.lanes[lane] = kept

            # Random Poisson arrival on this lane
            p_arrive = 1.0 - math.exp(-rates[lane] * dt)
            if self.rng.random() < p_arrive:
                can_spawn = True
                if self.lanes[lane]:
                    back_s = min(v.s for v in self.lanes[lane])
                    if back_s < -SPAWN_DIST + VEHICLE_MIN_GAP + 1.5:
                        can_spawn = False
                if can_spawn:
                    veh = self._acquire_vehicle()
                    if veh is not None:
                        veh.active = True
                        veh.lane = lane
                        veh.s = -SPAWN_DIST
                        veh.v = VEHICLE_FREE_SPEED * 0.75
                        self.lanes[lane].append(veh)
                        dirty_vehicles.append(veh)

        if dirty_vehicles:
            self._push_poses(dirty_vehicles)

        # Publish diagnostic GT queue counts (NOT read by detector.py or RL policy!)
        gt_msg = Int32MultiArray()
        gt_msg.data = [
            sum(1 for v in self.lanes[lane] if -ROI_END_DIST <= v.s <= -ROI_START_DIST)
            for lane in LANE_ORDER
        ]
        self.gt_pub.publish(gt_msg)

    def _push_all_poses(self) -> None:
        self._push_poses(self.pool)

    def _push_poses(self, vehicles: Sequence[PooledVehicle]) -> None:
        pv = Pose_V()
        for veh in vehicles:
            p = pv.pose.add()
            p.name = veh.name
            if veh.active and veh.lane is not None:
                lane_spec = LANES[veh.lane]
                x, y = lane_spec.s_to_xy(veh.s)
                yaw = lane_spec.heading_rad + veh.spec.yaw_offset_rad
                p.position.x = x
                p.position.y = y
                p.position.z = veh.spec.z_offset
                p.orientation.z = math.sin(yaw / 2.0)
                p.orientation.w = math.cos(yaw / 2.0)
            else:
                px, py, pz = self._park_xyz(veh.park_index)
                p.position.x = px
                p.position.y = py
                p.position.z = pz
                p.orientation.w = 1.0

        self.gz_node.request(self.gz_pose_srv, pv, Pose_V, Boolean, 500)


def _parse_rates(rates_str: str) -> Tuple[float, float, float, float]:
    parts = [float(x.strip()) for x in rates_str.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--rates must have 4 comma-separated floats: N,S,E,W")
    return (parts[0], parts[1], parts[2], parts[3])


def main() -> None:
    parser = argparse.ArgumentParser(description="Gazebo Sim 3D Fuel Traffic Manager")
    parser.add_argument("--world", default=WORLD_NAME, help="Gazebo world name")
    parser.add_argument("--pool-size", type=int, default=28, help="Number of pooled 3D Fuel vehicles")
    parser.add_argument(
        "--scenario",
        default="asymmetric_ns",
        choices=["balanced", "asymmetric_ns", "asymmetric_ew", "heavy_asymmetric", "shifting"],
        help="Traffic arrival demand preset",
    )
    parser.add_argument("--rates", type=_parse_rates, default=None, help="Custom arrival rates N,S,E,W (veh/s)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for fair A/B comparison")
    parser.add_argument("--hz", type=float, default=20.0, help="Pose update rate (Hz)")
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = TrafficManagerNode(
        world_name=args.world,
        pool_size=args.pool_size,
        scenario=args.scenario,
        custom_rates=args.rates,
        seed=args.seed,
        update_hz=args.hz,
    )
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
