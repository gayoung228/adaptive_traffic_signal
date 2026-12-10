"""Shared geometry, lane definitions, Fuel vehicle catalog, and camera parameters
for the 4-way Gazebo Sim intersection (`intersection.sdf`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

WORLD_NAME = "intersection"
LANE_ORDER: Tuple[str, str, str, str] = ("N", "S", "E", "W")

# Road & lane layout (meters)
ROAD_HALF_WIDTH = 4.5        # Total road width = 9.0 m (2 lanes x 4.5 m)
LANE_OFFSET = 2.25           # Center of each lane from road axis
STOP_LINE_DIST = 9.0         # Distance from intersection center (0, 0) to stop line
ROI_START_DIST = 8.5         # Slightly past stop line to catch front bumper inside ROI
ROI_END_DIST = 37.5          # Far edge of camera-visible queue ROI
SPAWN_DIST = 46.0            # Distance from center where vehicles enter the road
DESPAWN_DIST = 44.0          # Distance past center where vehicles exit & recycle

# Traffic kinematic parameters (shared closely with rl/fast_env.py)
VEHICLE_FREE_SPEED = 9.0     # m/s (~32 km/h urban intersection)
VEHICLE_ACCEL = 3.5          # m/s^2
VEHICLE_DECEL = 6.0          # m/s^2
VEHICLE_MIN_GAP = 6.8        # Center-to-center standstill gap (m) for ~4.6m cars
STOP_LINE_MARGIN = 2.6       # Front bumper offset from vehicle center (m)

# Off-screen parking area for inactive pooled vehicles
PARK_POS = (-180.0, -180.0, -15.0)

# Oblique elevated CCTV camera (1280x720, 52.7 deg telephoto HFOV, 27.1 deg pitch)
# Telephoto framing minimizes foreshortening so all 4 approach queues fit inside 1280x720
# with ~60-120px car sizes for reliable pretrained COCO YOLOv8n detection.
CCTV_POS: Tuple[float, float, float] = (-52.0, -52.0, 34.0)
CCTV_TARGET: Tuple[float, float, float] = (-5.0, -5.0, 0.0)
CCTV_HFOV_RAD: float = 0.92
CCTV_IMAGE_SIZE: Tuple[int, int] = (1280, 720)


def compute_cctv_rpy() -> Tuple[float, float, float]:
    dx = CCTV_TARGET[0] - CCTV_POS[0]
    dy = CCTV_TARGET[1] - CCTV_POS[1]
    dz = CCTV_TARGET[2] - CCTV_POS[2]
    yaw = math.atan2(dy, dx)
    pitch = math.atan2(-dz, math.hypot(dx, dy))
    return (0.0, pitch, yaw)


CCTV_RPY: Tuple[float, float, float] = compute_cctv_rpy()


@dataclass(frozen=True)
class LaneSpec:
    """1D linear track parameterization for one approach lane.

    Coordinate `s` increases in the direction of travel:
      - s = -SPAWN_DIST  : vehicle spawns
      - s = -STOP_LINE_DIST : stop line (vehicle stops at s = -STOP_LINE_DIST - STOP_LINE_MARGIN)
      - s = 0.0          : intersection center
      - s = +DESPAWN_DIST : vehicle exits and returns to pool
    """

    name: str
    origin_xy: Tuple[float, float]   # World (x, y) at s = 0 (lane centerline crossing)
    dir_xy: Tuple[float, float]      # Unit travel direction vector (dx, dy)
    heading_rad: float               # Yaw angle of travel direction in world frame

    def s_to_xy(self, s: float) -> Tuple[float, float]:
        return (
            self.origin_xy[0] + self.dir_xy[0] * s,
            self.origin_xy[1] + self.dir_xy[1] * s,
        )

    def roi_world_quad(self, half_width: float = 2.05, z: float = 0.0) -> List[Tuple[float, float, float]]:
        """Return 4 world corners of the approach queue ROI polygon [near -> far]."""
        dx, dy = self.dir_xy
        # Right normal of travel direction: (dy, -dx)
        nx, ny = dy, -dx
        s_near = -ROI_START_DIST
        s_far = -ROI_END_DIST
        p1 = self.s_to_xy(s_near)
        p2 = self.s_to_xy(s_far)
        return [
            (p1[0] - nx * half_width, p1[1] - ny * half_width, z),
            (p1[0] + nx * half_width, p1[1] + ny * half_width, z),
            (p2[0] + nx * half_width, p2[1] + ny * half_width, z),
            (p2[0] - nx * half_width, p2[1] - ny * half_width, z),
        ]


# Right-hand traffic convention:
#   N approach: travels South (-Y) in West lane (x = -2.25)
#   S approach: travels North (+Y) in East lane (x = +2.25)
#   E approach: travels West  (-X) in North lane (y = +2.25)
#   W approach: travels East  (+X) in South lane (y = -2.25)
LANES: Dict[str, LaneSpec] = {
    "N": LaneSpec("N", (-LANE_OFFSET, 0.0), (0.0, -1.0), -math.pi / 2.0),
    "S": LaneSpec("S", (+LANE_OFFSET, 0.0), (0.0, +1.0), +math.pi / 2.0),
    "E": LaneSpec("E", (0.0, +LANE_OFFSET), (-1.0, 0.0), math.pi),
    "W": LaneSpec("W", (0.0, -LANE_OFFSET), (+1.0, 0.0), 0.0),
}


@dataclass(frozen=True)
class FuelVehicleSpec:
    """OpenRobotics Gazebo Fuel 3D vehicle mesh configuration.

    `yaw_offset_rad` aligns the Fuel model's forward hood with Gazebo +X (heading=0).
    """

    key: str
    fuel_uri: str
    yaw_offset_rad: float
    z_offset: float
    length_m: float


# Verified OpenRobotics Fuel 3D vehicle models (distinct Ogre2 materials + car/truck/bus variety)
FUEL_VEHICLES: List[FuelVehicleSpec] = [
    FuelVehicleSpec(
        key="hatchback_red",
        fuel_uri="https://fuel.gazebosim.org/1.0/OpenRobotics/models/Hatchback%20red",
        yaw_offset_rad=0.0,
        z_offset=0.0,
        length_m=4.4,
    ),
    FuelVehicleSpec(
        key="pickup",
        fuel_uri="https://fuel.gazebosim.org/1.0/OpenRobotics/models/Pickup",
        yaw_offset_rad=0.0,
        z_offset=0.0,
        length_m=5.0,
    ),
    FuelVehicleSpec(
        key="suv",
        fuel_uri="https://fuel.gazebosim.org/1.0/OpenRobotics/models/SUV",
        yaw_offset_rad=0.0,
        z_offset=0.0,
        length_m=4.8,
    ),
    FuelVehicleSpec(
        key="ambulance",
        fuel_uri="https://fuel.gazebosim.org/1.0/OpenRobotics/models/Ambulance",
        yaw_offset_rad=math.pi / 2.0,
        z_offset=0.0,
        length_m=5.8,
    ),
]


# Central traffic light lamp poses (active visible vs hidden parked underground).
# Central pole sits at (0, 0), clear of all 4 lanes (lane centers at +/-2.25 m).
# NS signal faces -Y (south/camera) and +Y (north); EW signal faces -X (west/camera) and +X (east).
TRAFFIC_LIGHT_LAMPS: Dict[str, Tuple[float, float, float]] = {
    # NS facing -Y (visible from SW CCTV camera)
    "tl_ns_red_s":    (0.0, -0.52, 5.75),
    "tl_ns_yellow_s": (0.0, -0.52, 4.95),
    "tl_ns_green_s":  (0.0, -0.52, 4.15),
    # NS facing +Y
    "tl_ns_red_n":    (0.0, +0.52, 5.75),
    "tl_ns_yellow_n": (0.0, +0.52, 4.95),
    "tl_ns_green_n":  (0.0, +0.52, 4.15),
    # EW facing -X (visible from SW CCTV camera)
    "tl_ew_red_w":    (-0.52, 0.0, 5.75),
    "tl_ew_yellow_w": (-0.52, 0.0, 4.95),
    "tl_ew_green_w":  (-0.52, 0.0, 4.15),
    # EW facing +X
    "tl_ew_red_e":    (+0.52, 0.0, 5.75),
    "tl_ew_yellow_e": (+0.52, 0.0, 4.95),
    "tl_ew_green_e":  (+0.52, 0.0, 4.15),
}

LAMP_HIDDEN_POS: Tuple[float, float, float] = (0.0, 0.0, -25.0)
