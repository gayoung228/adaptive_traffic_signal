"""ROS 2 <-> Gazebo Sim traffic light controller node.

Subscribes:
  /traffic_light/cmd   (std_msgs/Int32): 0=NS_GREEN, 1=NS_YELLOW, 2=EW_GREEN, 3=EW_YELLOW

Publishes:
  /traffic_light/state (std_msgs/Int32): current active signal state (10 Hz + on change)

Updates the 12 emissive traffic-light lamp visuals in Gazebo Sim (`intersection.sdf`)
via native `gz.transport13` `/world/intersection/set_pose_vector`.
"""

from __future__ import annotations

import argparse
import glob
import sys
from typing import Dict, Set

# Ensure ROS 2 Jazzy Gazebo Python bindings are discoverable automatically
for _gz_py in sorted(glob.glob("/opt/ros/*/opt/gz_*_vendor/lib/python")):
    if _gz_py not in sys.path:
        sys.path.insert(0, _gz_py)

import gz.transport13 as gzt
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.pose_v_pb2 import Pose_V
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32

from rl.signal_fsm import LIGHT_STATE_NAMES, LightState
from sim.lane_geometry import LAMP_HIDDEN_POS, TRAFFIC_LIGHT_LAMPS, WORLD_NAME

ACTIVE_LAMPS_BY_STATE: Dict[LightState, Set[str]] = {
    LightState.NS_GREEN: {
        "tl_ns_green_s", "tl_ns_green_n",
        "tl_ew_red_w", "tl_ew_red_e",
    },
    LightState.NS_YELLOW: {
        "tl_ns_yellow_s", "tl_ns_yellow_n",
        "tl_ew_red_w", "tl_ew_red_e",
    },
    LightState.EW_GREEN: {
        "tl_ns_red_s", "tl_ns_red_n",
        "tl_ew_green_w", "tl_ew_green_e",
    },
    LightState.EW_YELLOW: {
        "tl_ns_red_s", "tl_ns_red_n",
        "tl_ew_yellow_w", "tl_ew_yellow_e",
    },
}


class TrafficLightControllerNode(Node):
    """Bridges ROS 2 signal commands to Gazebo visual traffic lights and state topic."""

    def __init__(self, world_name: str = WORLD_NAME, initial_state: LightState = LightState.NS_GREEN) -> None:
        super().__init__("traffic_light_controller")
        self.world_name = world_name
        self.set_pose_service = f"/world/{world_name}/set_pose_vector"
        self.gz_node = gzt.Node()

        self.current_state = LightState(initial_state)
        self.state_pub = self.create_publisher(Int32, "/traffic_light/state", 10)
        self.cmd_sub = self.create_subscription(Int32, "/traffic_light/cmd", self._on_cmd, 10)

        # Republish state periodically so late-joining nodes stay synchronized
        self.create_timer(0.1, self._publish_state)

        # Apply initial lamp visuals in Gazebo
        self._apply_gazebo_lamps(self.current_state)
        self._publish_state()
        self.get_logger().info(
            f"TrafficLightController ready (world={world_name}, initial={LIGHT_STATE_NAMES[self.current_state]})"
        )

    def _on_cmd(self, msg: Int32) -> None:
        try:
            new_state = LightState(int(msg.data))
        except ValueError:
            self.get_logger().warning(f"Ignoring invalid traffic light command: {msg.data}")
            return

        if new_state != self.current_state:
            self.current_state = new_state
            self._apply_gazebo_lamps(new_state)
            self._publish_state()
            self.get_logger().info(f"Signal -> {LIGHT_STATE_NAMES[new_state]}")

    def _publish_state(self) -> None:
        out = Int32()
        out.data = int(self.current_state)
        self.state_pub.publish(out)

    def _apply_gazebo_lamps(self, state: LightState) -> None:
        active = ACTIVE_LAMPS_BY_STATE[state]
        pv = Pose_V()
        for lamp_name, on_pos in TRAFFIC_LIGHT_LAMPS.items():
            p = pv.pose.add()
            p.name = lamp_name
            x, y, z = on_pos if lamp_name in active else LAMP_HIDDEN_POS
            p.position.x = x
            p.position.y = y
            p.position.z = z
            p.orientation.w = 1.0

        ok, _resp = self.gz_node.request(self.set_pose_service, pv, Pose_V, Boolean, 1000)
        if not ok:
            self.get_logger().warning(f"Failed calling {self.set_pose_service}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ROS 2 <-> Gazebo Traffic Light Controller")
    parser.add_argument("--world", default=WORLD_NAME, help="Gazebo world name")
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = TrafficLightControllerNode(world_name=args.world)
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
