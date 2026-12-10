"""Shared traffic signal state machine and 7-D fairness-aware state encoding.

Zero dependency on Gazebo, ROS 2, PyTorch, or Stable-Baselines3 so this module
can be deployed directly on edge hardware (e.g., TOPST) alongside ONNX Runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

import numpy as np

OBS_DIM = 7  # [N, S, E, W, current_phase, phase_elapsed_time, red_queue_wait_time]


class SignalPhase(IntEnum):
    """High-level green direction phase used by the RL MDP."""

    NS_GREEN = 0  # North-South straight green, East-West red
    EW_GREEN = 1  # East-West straight green, North-South red


class LightState(IntEnum):
    """Low-level 4-state signal lamp state including yellow clearance buffer."""

    NS_GREEN = 0   # NS=GREEN,  EW=RED
    NS_YELLOW = 1  # NS=YELLOW, EW=RED
    EW_GREEN = 2   # NS=RED,    EW=GREEN
    EW_YELLOW = 3  # NS=RED,    EW=YELLOW


LIGHT_STATE_NAMES = {
    LightState.NS_GREEN: "NS_GREEN",
    LightState.NS_YELLOW: "NS_YELLOW",
    LightState.EW_GREEN: "EW_GREEN",
    LightState.EW_YELLOW: "EW_YELLOW",
}


@dataclass(frozen=True)
class SignalConfig:
    """Shared timing, fairness, and normalization constants for RL training and live inference."""

    min_green_time: float = 5.0        # Minimum green duration before switch is allowed (s)
    yellow_time: float = 2.0           # Yellow clearance buffer duration (s)
    max_green_time: float = 45.0       # Normalization horizon for elapsed phase time (s)
    max_red_wait_time: float = 25.0    # Anti-starvation cap: max continuous wait for blocked cars (s)
    enforce_max_red_wait: bool = True  # Force switch once blocked cars wait >= max_red_wait_time
    max_lane_count: float = 10.0       # Normalization ceiling for per-lane waiting count


def encode_observation(
    lane_counts: Sequence[float],
    current_phase: int,
    phase_elapsed_time: float,
    red_queue_wait_time: float = 0.0,
    config: SignalConfig = SignalConfig(),
) -> np.ndarray:
    """Encode 7-D normalized RL state vector (strictly CCTV-observable, zero GT):

    [N_count, S_count, E_count, W_count, current_phase, phase_elapsed_time, red_queue_wait_time]
    All values are float32 clipped to [0.0, 1.0].
    """
    if len(lane_counts) != 4:
        raise ValueError(f"Expected 4 lane counts [N, S, E, W], got {len(lane_counts)}")

    n_norm = min(max(float(lane_counts[0]) / config.max_lane_count, 0.0), 1.0)
    s_norm = min(max(float(lane_counts[1]) / config.max_lane_count, 0.0), 1.0)
    e_norm = min(max(float(lane_counts[2]) / config.max_lane_count, 0.0), 1.0)
    w_norm = min(max(float(lane_counts[3]) / config.max_lane_count, 0.0), 1.0)
    phase_norm = 1.0 if int(current_phase) == int(SignalPhase.EW_GREEN) else 0.0
    elapsed_norm = min(max(float(phase_elapsed_time) / config.max_green_time, 0.0), 1.0)
    red_wait_norm = min(max(float(red_queue_wait_time) / config.max_red_wait_time, 0.0), 1.0)

    return np.array(
        [n_norm, s_norm, e_norm, w_norm, phase_norm, elapsed_norm, red_wait_norm],
        dtype=np.float32,
    )


class TrafficSignalFSM:
    """Deterministic traffic signal FSM enforcing min-green, yellow buffer,
    and anti-starvation max-red-wait fairness.

    `red_queue_wait_time` is tracked purely from `[N, S, E, W]` lane counts and
    the signal clock (zero simulator Ground Truth required), making it identical
    across `rl/fast_env.py`, Gazebo CCTV (`app/run_demo.py`), and TOPST edge runs.
    """

    def __init__(
        self,
        config: SignalConfig = SignalConfig(),
        initial_phase: SignalPhase = SignalPhase.NS_GREEN,
    ) -> None:
        self.config = config
        self.current_phase: SignalPhase = SignalPhase(initial_phase)
        self.in_yellow: bool = False
        self.phase_elapsed_time: float = 0.0
        self.yellow_elapsed_time: float = 0.0
        self.red_queue_wait_time: float = 0.0
        self.total_switches: int = 0
        self.forced_starvation_switches: int = 0

    def reset(self, initial_phase: SignalPhase = SignalPhase.NS_GREEN) -> None:
        self.current_phase = SignalPhase(initial_phase)
        self.in_yellow = False
        self.phase_elapsed_time = 0.0
        self.yellow_elapsed_time = 0.0
        self.red_queue_wait_time = 0.0
        self.total_switches = 0
        self.forced_starvation_switches = 0

    @property
    def light_state(self) -> LightState:
        if self.current_phase == SignalPhase.NS_GREEN:
            return LightState.NS_YELLOW if self.in_yellow else LightState.NS_GREEN
        return LightState.EW_YELLOW if self.in_yellow else LightState.EW_GREEN

    @property
    def can_switch(self) -> bool:
        return (not self.in_yellow) and (
            self.phase_elapsed_time >= self.config.min_green_time - 1e-6
        )

    @property
    def must_switch_for_fairness(self) -> bool:
        """True when blocked direction has waited continuously >= max_red_wait_time."""
        return (
            self.config.enforce_max_red_wait
            and self.can_switch
            and (self.red_queue_wait_time >= self.config.max_red_wait_time - 1e-6)
        )

    def get_red_demand(self, lane_counts: Sequence[float]) -> float:
        """Return total detected vehicles waiting on the currently blocked (RED) axis."""
        if self.current_phase == SignalPhase.NS_GREEN:
            return float(lane_counts[2]) + float(lane_counts[3])
        return float(lane_counts[0]) + float(lane_counts[1])

    def update_red_wait(self, lane_counts: Sequence[float], dt: float) -> None:
        """Update how long vehicles on the blocked direction have been waiting continuously."""
        if dt <= 0.0 or self.in_yellow:
            return
        if self.get_red_demand(lane_counts) > 0.0:
            self.red_queue_wait_time += dt
        else:
            self.red_queue_wait_time = 0.0

    def request_action(self, action: int, *, forced_by_fairness: bool = False) -> bool:
        """Apply discrete RL action (0=KEEP, 1=SWITCH).

        Returns True iff a phase switch (entering yellow buffer) was triggered.
        """
        should_switch = (int(action) == 1) or forced_by_fairness or self.must_switch_for_fairness
        if should_switch and self.can_switch:
            if forced_by_fairness or (int(action) == 0 and self.must_switch_for_fairness):
                self.forced_starvation_switches += 1
            self.in_yellow = True
            self.yellow_elapsed_time = 0.0
            self.total_switches += 1
            return True
        return False

    def advance(self, dt: float) -> bool:
        """Advance FSM clock by `dt` seconds.

        Returns True iff a yellow-to-green phase transition completed during this step.
        """
        if dt <= 0.0:
            return False

        if self.in_yellow:
            self.yellow_elapsed_time += dt
            if self.yellow_elapsed_time >= self.config.yellow_time - 1e-6:
                self.in_yellow = False
                self.yellow_elapsed_time = 0.0
                self.current_phase = (
                    SignalPhase.EW_GREEN
                    if self.current_phase == SignalPhase.NS_GREEN
                    else SignalPhase.NS_GREEN
                )
                self.phase_elapsed_time = 0.0
                self.red_queue_wait_time = 0.0
                return True
            return False

        self.phase_elapsed_time += dt
        return False

    def is_lane_green(self, lane: str) -> bool:
        """Return True if the specified lane ('N', 'S', 'E', 'W') currently has GREEN."""
        if self.in_yellow:
            return False
        if lane in ("N", "S"):
            return self.current_phase == SignalPhase.NS_GREEN
        if lane in ("E", "W"):
            return self.current_phase == SignalPhase.EW_GREEN
        raise ValueError(f"Unknown lane: {lane}")

    def encode_state(self, lane_counts: Sequence[float]) -> np.ndarray:
        return encode_observation(
            lane_counts=lane_counts,
            current_phase=int(self.current_phase),
            phase_elapsed_time=self.phase_elapsed_time,
            red_queue_wait_time=self.red_queue_wait_time,
            config=self.config,
        )
