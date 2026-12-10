"""Fast Gymnasium 4-way intersection environment optimized for fair, low
per-vehicle waiting time (anti-starvation + balanced NS/EW passage probability).

Key algorithmic design:
1. Per-vehicle wait tracking: every vehicle accumulates stopped/queue waiting
   time (`wait_time`) and total control delay (`delay_time`) until it clears
   the stop line. Episode metrics include BOTH passed vehicles AND vehicles
   still waiting at truncation so starving a direction can never game the average.
2. Convex age-weighted waiting-time reward: each waiting vehicle incurs per-second
   cost `1 + alpha * (wait_time / W_ref)^2`, preventing a single long-waiting car
   from being starved by higher-volume opposing traffic.
3. Directional passage-probability fairness penalty: penalizes imbalance between
   NS and EW passage ratios `|P_NS/A_NS - P_EW/A_EW|` so vehicles have similar
   passage probabilities across directions while minimizing average wait per car.
4. CCTV-observable 7-D state (`OBS_DIM=7`): includes `red_queue_wait_time` tracked
   purely from `[N, S, E, W]` counts (zero Ground Truth required at deployment),
   paired with a hard `max_red_wait_time` anti-starvation guard in TrafficSignalFSM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .signal_fsm import OBS_DIM, SignalConfig, SignalPhase, TrafficSignalFSM

LANE_ORDER: Tuple[str, str, str, str] = ("N", "S", "E", "W")

# Geometry & kinematics aligned with sim/lane_geometry.py
SPAWN_S = -46.0
ROI_END_S = -37.5
STOP_LINE_S = -9.0
ROI_START_S = -8.5
DESPAWN_S = 44.0

FREE_SPEED = 9.0        # m/s
ACCEL = 3.5             # m/s^2
DECEL = 6.0             # m/s^2
MIN_GAP = 6.8           # center-to-center standstill spacing (m)
STOP_MARGIN = 2.6       # bumper offset behind stop line (m)
STOP_POS_S = STOP_LINE_S - STOP_MARGIN  # -11.6 m
WAIT_SPEED_THRESH = 2.0  # m/s below which an upstream vehicle is counted as waiting


@dataclass
class _SimVehicle:
    lane: str
    s: float
    v: float
    spawn_time: float = 0.0
    wait_time: float = 0.0       # Seconds spent stopped/creeping upstream of stop line
    delay_time: float = 0.0      # Continuous control delay: integral of (1 - v/v_max) dt
    passed_stop: bool = False    # True once front passes stop line
    counted_arrival: bool = True # Included in episode arrival/fairness statistics


SCENARIO_PRESETS: Dict[str, Tuple[float, float, float, float]] = {
    "balanced": (0.14, 0.14, 0.14, 0.14),
    "asymmetric_ns": (0.24, 0.22, 0.05, 0.05),
    "asymmetric_ew": (0.05, 0.05, 0.24, 0.22),
    "heavy_asymmetric": (0.28, 0.24, 0.04, 0.04),
    "shifting": (0.25, 0.22, 0.04, 0.04),  # Flips to EW-heavy mid-episode
}


class FastIntersectionEnv(gym.Env):
    """Fairness-aware 4-way traffic signal Gymnasium environment.

    Observation (7-D float32 in [0, 1], strictly CCTV-observable):
        [N_count, S_count, E_count, W_count, current_phase, phase_elapsed_time, red_queue_wait_time]
    Action (Discrete 2):
        0 = keep current phase
        1 = switch phase (subject to min_green_time + yellow_time buffer + anti-starvation cap)
    Reward:
        - convex_age_weighted_waiting_cost
        - directional_passage_fairness_penalty
        - starvation_forced_switch_penalty
        - unnecessary_switch_penalty
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario: str = "random_domain",
        arrival_rates: Optional[Sequence[float]] = None,
        episode_seconds: int = 300,
        decision_dt: float = 2.0,
        sim_substeps: int = 5,
        signal_config: SignalConfig = SignalConfig(),
        wait_age_alpha: float = 2.0,
        wait_age_ref_sec: float = 10.0,
        fairness_weight: float = 6.0,
        starvation_penalty: float = 8.0,
        switch_penalty: float = 1.5,
        unnecessary_switch_penalty: float = 3.5,
        obs_noise_prob: float = 0.0,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.scenario = scenario
        self.custom_arrival_rates = (
            tuple(float(r) for r in arrival_rates) if arrival_rates is not None else None
        )
        self.episode_seconds = int(episode_seconds)
        self.decision_dt = float(decision_dt)
        self.sim_substeps = int(sim_substeps)
        self.sub_dt = 1.0 / float(self.sim_substeps)  # 0.2 s physics substep
        self.signal_config = signal_config

        # Fairness & per-vehicle waiting-time reward hyperparameters
        self.wait_age_alpha = float(wait_age_alpha)
        self.wait_age_ref_sec = float(wait_age_ref_sec)
        self.fairness_weight = float(fairness_weight)
        self.starvation_penalty = float(starvation_penalty)
        self.switch_penalty = float(switch_penalty)
        self.unnecessary_switch_penalty = float(unnecessary_switch_penalty)
        self.obs_noise_prob = float(obs_noise_prob)

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)

        self.fsm = TrafficSignalFSM(config=self.signal_config)
        self.lanes: Dict[str, List[_SimVehicle]] = {lane: [] for lane in LANE_ORDER}
        self._rates: Dict[str, float] = {lane: 0.14 for lane in LANE_ORDER}
        self._active_scenario_name: str = scenario
        self._time_elapsed: float = 0.0
        self._step_count: int = 0
        self._cumulative_waiting: float = 0.0

        # Per-vehicle & per-lane fairness statistics (reset after warm-up)
        self._arrivals_by_lane: Dict[str, int] = {lane: 0 for lane in LANE_ORDER}
        self._passed_by_lane: Dict[str, int] = {lane: 0 for lane in LANE_ORDER}
        self._completed_waits: List[float] = []
        self._completed_delays: List[float] = []
        self._completed_waits_by_axis: Dict[str, List[float]] = {"NS": [], "EW": []}
        self._recording_stats: bool = False

        self._rng = np.random.default_rng(seed)

    def _sample_episode_rates(self) -> None:
        if self.custom_arrival_rates is not None:
            for lane, rate in zip(LANE_ORDER, self.custom_arrival_rates):
                self._rates[lane] = rate
            self._active_scenario_name = "custom"
            return

        if self.scenario == "random_domain":
            regime = self._rng.choice(
                ["balanced", "asymmetric_ns", "asymmetric_ew", "shifting", "random_asym"],
                p=[0.20, 0.25, 0.25, 0.20, 0.10],
            )
            self._active_scenario_name = str(regime)
            if regime == "random_asym":
                vals = self._rng.uniform(0.03, 0.28, size=4)
                for lane, r in zip(LANE_ORDER, vals):
                    self._rates[lane] = float(r)
            else:
                base = SCENARIO_PRESETS[str(regime)]
                jitter = self._rng.uniform(0.85, 1.15, size=4)
                for lane, r, j in zip(LANE_ORDER, base, jitter):
                    self._rates[lane] = float(np.clip(r * j, 0.02, 0.34))
        else:
            if self.scenario not in SCENARIO_PRESETS:
                raise ValueError(
                    f"Unknown scenario '{self.scenario}'. Available: {list(SCENARIO_PRESETS) + ['random_domain']}"
                )
            self._active_scenario_name = self.scenario
            for lane, r in zip(LANE_ORDER, SCENARIO_PRESETS[self.scenario]):
                self._rates[lane] = float(r)

    def _current_lane_rates(self) -> Dict[str, float]:
        if self._active_scenario_name == "shifting":
            block = int(self._time_elapsed // 100.0) % 2
            if block == 0:
                return {"N": 0.25, "S": 0.22, "E": 0.04, "W": 0.04}
            return {"N": 0.04, "S": 0.04, "E": 0.25, "W": 0.22}
        return self._rates

    def _get_roi_counts(self) -> List[int]:
        """Count vehicles inside the camera-visible approach ROI [-37.5, -8.5]."""
        return [
            sum(1 for v in self.lanes[lane] if ROI_END_S <= v.s <= ROI_START_S)
            for lane in LANE_ORDER
        ]

    @staticmethod
    def _lane_axis(lane: str) -> str:
        return "NS" if lane in ("N", "S") else "EW"

    def _axis_pass_rates(self) -> Tuple[float, float]:
        """Return empirical passage probabilities (clearance ratios) for NS and EW."""
        ns_arr = self._arrivals_by_lane["N"] + self._arrivals_by_lane["S"]
        ew_arr = self._arrivals_by_lane["E"] + self._arrivals_by_lane["W"]
        ns_pass = self._passed_by_lane["N"] + self._passed_by_lane["S"]
        ew_pass = self._passed_by_lane["E"] + self._passed_by_lane["W"]
        r_ns = float(ns_pass) / float(ns_arr) if ns_arr > 0 else 1.0
        r_ew = float(ew_pass) / float(ew_arr) if ew_arr > 0 else 1.0
        return r_ns, r_ew

    def _compute_fairness_metrics(self) -> Dict[str, float]:
        """Compute comprehensive per-vehicle wait time & passage-probability fairness stats.

        Includes ALL vehicles that entered the episode (both passed AND still queued
        upstream) so starving any direction immediately penalizes every metric.
        """
        all_waits = list(self._completed_waits)
        all_delays = list(self._completed_delays)
        axis_waits = {
            "NS": list(self._completed_waits_by_axis["NS"]),
            "EW": list(self._completed_waits_by_axis["EW"]),
        }

        for lane in LANE_ORDER:
            ax = self._lane_axis(lane)
            for v in self.lanes[lane]:
                if v.counted_arrival and (not v.passed_stop):
                    all_waits.append(v.wait_time)
                    all_delays.append(v.delay_time)
                    axis_waits[ax].append(v.wait_time)

        if all_waits:
            arr_w = np.asarray(all_waits, dtype=np.float64)
            mean_wait_veh = float(np.mean(arr_w))
            max_wait_veh = float(np.max(arr_w))
            p95_wait_veh = float(np.percentile(arr_w, 95))
            mean_delay_veh = float(np.mean(all_delays))
        else:
            mean_wait_veh = 0.0
            max_wait_veh = 0.0
            p95_wait_veh = 0.0
            mean_delay_veh = 0.0

        ns_mean_wait = float(np.mean(axis_waits["NS"])) if axis_waits["NS"] else 0.0
        ew_mean_wait = float(np.mean(axis_waits["EW"])) if axis_waits["EW"] else 0.0

        r_ns, r_ew = self._axis_pass_rates()
        pass_rate_gap = abs(r_ns - r_ew)

        # Jain's fairness index across active lanes' passage probabilities
        lane_rates = [
            float(self._passed_by_lane[l]) / float(self._arrivals_by_lane[l])
            for l in LANE_ORDER
            if self._arrivals_by_lane[l] > 0
        ]
        if lane_rates and sum(r * r for r in lane_rates) > 1e-12:
            s1 = sum(lane_rates)
            s2 = sum(r * r for r in lane_rates)
            fairness_index = (s1 * s1) / (float(len(lane_rates)) * s2)
        else:
            fairness_index = 1.0

        return {
            "mean_wait_per_vehicle": mean_wait_veh,
            "mean_delay_per_vehicle": mean_delay_veh,
            "max_wait_vehicle": max_wait_veh,
            "p95_wait_vehicle": p95_wait_veh,
            "ns_mean_wait": ns_mean_wait,
            "ew_mean_wait": ew_mean_wait,
            "ns_pass_rate": r_ns,
            "ew_pass_rate": r_ew,
            "pass_rate_gap": pass_rate_gap,
            "fairness_index": float(fairness_index),
            "throughput": int(sum(self._passed_by_lane.values())),
            "total_arrivals": int(sum(self._arrivals_by_lane.values())),
        }

    def _step_physics(self, dt: float) -> None:
        rates = self._current_lane_rates()

        for lane in LANE_ORDER:
            vehicles = self.lanes[lane]
            vehicles.sort(key=lambda x: x.s, reverse=True)
            is_green = self.fsm.is_lane_green(lane)

            for idx, veh in enumerate(vehicles):
                target_speed = FREE_SPEED

                # 1) Red/yellow stop line constraint for vehicles upstream of stop line
                if (not is_green) and (veh.s <= STOP_POS_S + 0.5):
                    dist_to_stop = STOP_POS_S - veh.s
                    if dist_to_stop <= 0.15:
                        target_speed = 0.0
                    else:
                        brake_v = np.sqrt(max(0.0, 2.0 * (DECEL * 0.75) * dist_to_stop))
                        target_speed = min(target_speed, float(brake_v))

                # 2) Leading vehicle car-following constraint
                if idx > 0:
                    lead = vehicles[idx - 1]
                    gap = lead.s - veh.s - MIN_GAP
                    if gap <= 0.1:
                        target_speed = 0.0
                    else:
                        follow_v = np.sqrt(max(0.0, 2.0 * (DECEL * 0.8) * gap))
                        target_speed = min(target_speed, float(follow_v))

                if veh.v < target_speed:
                    veh.v = min(target_speed, veh.v + ACCEL * dt)
                else:
                    veh.v = max(target_speed, veh.v - DECEL * dt)

                new_s = veh.s + veh.v * dt

                # Hard safety clamps to prevent overlap or red-light overshoot
                if (not is_green) and (veh.s <= STOP_POS_S + 0.5) and (new_s > STOP_POS_S):
                    new_s = STOP_POS_S
                    veh.v = 0.0
                if idx > 0:
                    max_s = vehicles[idx - 1].s - MIN_GAP
                    if new_s > max_s:
                        new_s = max_s
                        veh.v = min(veh.v, vehicles[idx - 1].v)

                veh.s = new_s

                # Accumulate per-vehicle waiting time & control delay before stop line
                if not veh.passed_stop:
                    if veh.s > ROI_START_S:
                        veh.passed_stop = True
                        if self._recording_stats and veh.counted_arrival:
                            self._passed_by_lane[lane] += 1
                            self._completed_waits.append(veh.wait_time)
                            self._completed_delays.append(veh.delay_time)
                            self._completed_waits_by_axis[self._lane_axis(lane)].append(veh.wait_time)
                    else:
                        if veh.v < WAIT_SPEED_THRESH:
                            veh.wait_time += dt
                        veh.delay_time += dt * max(0.0, 1.0 - veh.v / FREE_SPEED)

            # Despawn exited vehicles
            self.lanes[lane] = [veh for veh in vehicles if veh.s < DESPAWN_S]

            # Random Poisson arrival if spawn zone is clear
            p_arrive = 1.0 - float(np.exp(-rates[lane] * dt))
            if self._rng.random() < p_arrive:
                can_spawn = True
                if self.lanes[lane]:
                    back_s = min(v.s for v in self.lanes[lane])
                    if back_s < SPAWN_S + MIN_GAP + 1.0:
                        can_spawn = False
                if can_spawn:
                    new_v = _SimVehicle(
                        lane=lane,
                        s=SPAWN_S,
                        v=FREE_SPEED * 0.7,
                        spawn_time=self._time_elapsed,
                        counted_arrival=self._recording_stats,
                    )
                    self.lanes[lane].append(new_v)
                    if self._recording_stats:
                        self._arrivals_by_lane[lane] += 1

        # Advance FSM signal clock & CCTV-observable red-queue wait timer
        roi_counts = self._get_roi_counts()
        self.fsm.advance(dt)
        self.fsm.update_red_wait(roi_counts, dt)
        self._time_elapsed += dt

    def _compute_tick_cost(self) -> float:
        """Compute 1-second fairness-aware per-vehicle waiting cost.

        1) Convex age-weighted waiting cost across all waiting/slow upstream vehicles:
           sum_i (1 + alpha * (w_i / W_ref)^2)
           Strongly discourages starving any single vehicle while directly minimizing
           mean waiting time per vehicle.
        2) Directional passage-probability imbalance penalty:
           fairness_weight * |r_NS - r_EW|
           Encourages equal passage probability across NS and EW directions.
        """
        convex_wait_cost = 0.0
        for lane in LANE_ORDER:
            for v in self.lanes[lane]:
                if not v.passed_stop:
                    # Include stopped/queued vehicles (and light cost for approaching)
                    is_waiting = (v.v < WAIT_SPEED_THRESH) or (v.wait_time > 0.0)
                    if is_waiting:
                        age_ratio = v.wait_time / max(self.wait_age_ref_sec, 1e-3)
                        convex_wait_cost += 1.0 + self.wait_age_alpha * (age_ratio * age_ratio)
                    elif v.s >= ROI_END_S:
                        # Small baseline cost while still in ROI approaching
                        convex_wait_cost += 0.25

        # Directional passage-probability fairness penalty once both axes have traffic
        ns_arr = self._arrivals_by_lane["N"] + self._arrivals_by_lane["S"]
        ew_arr = self._arrivals_by_lane["E"] + self._arrivals_by_lane["W"]
        fairness_cost = 0.0
        if ns_arr >= 2 and ew_arr >= 2:
            r_ns, r_ew = self._axis_pass_rates()
            fairness_cost = self.fairness_weight * abs(r_ns - r_ew)

        return convex_wait_cost + fairness_cost

    def _build_obs(self, roi_counts: List[int]) -> np.ndarray:
        obs_counts = list(roi_counts)
        if self.obs_noise_prob > 0.0:
            for i in range(4):
                if self._rng.random() < self.obs_noise_prob:
                    obs_counts[i] = max(0, obs_counts[i] + int(self._rng.choice([-1, 1])))
        return self.fsm.encode_state(obs_counts)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        initial_phase = (
            SignalPhase(int(self._rng.integers(0, 2)))
            if self.scenario == "random_domain"
            else SignalPhase.NS_GREEN
        )
        self.fsm.reset(initial_phase=initial_phase)
        self.lanes = {lane: [] for lane in LANE_ORDER}
        self._time_elapsed = 0.0
        self._cumulative_waiting = 0.0
        self._step_count = 0
        self._recording_stats = False
        self._arrivals_by_lane = {lane: 0 for lane in LANE_ORDER}
        self._passed_by_lane = {lane: 0 for lane in LANE_ORDER}
        self._completed_waits = []
        self._completed_delays = []
        self._completed_waits_by_axis = {"NS": [], "EW": []}
        self._sample_episode_rates()

        # Brief 12-second warm-up so episode starts with realistic approaching vehicles
        for _ in range(int(12.0 / self.sub_dt)):
            self._step_physics(self.sub_dt)

        # Reset episode clock & begin recording statistics cleanly for all upstream cars
        self.fsm.phase_elapsed_time = self.signal_config.min_green_time
        self.fsm.red_queue_wait_time = 0.0
        self._time_elapsed = 0.0
        self._cumulative_waiting = 0.0
        self._step_count = 0
        self._recording_stats = True
        for lane in LANE_ORDER:
            for v in self.lanes[lane]:
                if not v.passed_stop:
                    v.wait_time = 0.0
                    v.delay_time = 0.0
                    v.spawn_time = 0.0
                    v.counted_arrival = True
                    self._arrivals_by_lane[lane] += 1
                else:
                    v.counted_arrival = False

        counts = self._get_roi_counts()
        return self._build_obs(counts), {
            "counts": counts,
            "scenario": self._active_scenario_name,
            "light_state": int(self.fsm.light_state),
        }

    def _advance_seconds(self, num_seconds: float) -> Tuple[float, float]:
        """Advance physics by `num_seconds` (1.0s ticks), accumulating convex wait + fairness cost."""
        total_roi_wait_sec = 0.0
        total_cost_sec = 0.0
        ticks = max(1, int(round(num_seconds)))
        for _ in range(ticks):
            if self._time_elapsed >= float(self.episode_seconds):
                break
            for _sub in range(self.sim_substeps):
                self._step_physics(self.sub_dt)
            self._step_count += 1
            roi_w = float(sum(self._get_roi_counts()))
            self._cumulative_waiting += roi_w
            total_roi_wait_sec += roi_w
            total_cost_sec += self._compute_tick_cost()
        return total_roi_wait_sec, total_cost_sec

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute a legal traffic decision:
          - action=0 (KEEP): maintain current green for `decision_dt` seconds,
            UNLESS `max_red_wait_time` anti-starvation ceiling forces a switch!
          - action=1 (SWITCH): run `yellow_time` (2s) clearance buffer + flip phase
            + mandatory `min_green_time` (5s) of the new green phase.
        """
        act = int(action)
        counts_before = self._get_roi_counts()

        if self.fsm.current_phase == SignalPhase.NS_GREEN:
            green_demand = counts_before[0] + counts_before[1]
            red_demand = counts_before[2] + counts_before[3]
        else:
            green_demand = counts_before[2] + counts_before[3]
            red_demand = counts_before[0] + counts_before[1]

        penalty = 0.0
        switched = False
        forced_switch = False

        if self.fsm.must_switch_for_fairness and act == 0:
            # Anti-starvation safety override: agent held red queue too long!
            switched = self.fsm.request_action(1, forced_by_fairness=True)
            forced_switch = True
            penalty += self.starvation_penalty + self.switch_penalty
            step_seconds = self.signal_config.yellow_time + self.signal_config.min_green_time
        elif act == 1 and self.fsm.can_switch:
            switched = self.fsm.request_action(1)
            penalty += self.switch_penalty
            # Penalize unnecessary switch when cross street has no waiting vehicles
            if red_demand == 0 and green_demand > 0:
                penalty += self.unnecessary_switch_penalty
            elif red_demand == 0 and green_demand == 0:
                penalty += self.unnecessary_switch_penalty * 0.75
            step_seconds = self.signal_config.yellow_time + self.signal_config.min_green_time
        else:
            step_seconds = self.decision_dt

        _roi_sec, cost_sec = self._advance_seconds(step_seconds)

        roi_counts = self._get_roi_counts()
        total_roi_waiting = float(sum(roi_counts))

        # Scaled negative cost keeps Q-values cleanly conditioned for DQN
        reward = -(cost_sec + penalty) * 0.1

        terminated = False
        truncated = self._time_elapsed >= float(self.episode_seconds)

        obs = self._build_obs(roi_counts)
        fair_metrics = self._compute_fairness_metrics()
        info: Dict[str, Any] = {
            "counts": roi_counts,
            "total_waiting": total_roi_waiting,
            "mean_waiting": self._cumulative_waiting / float(max(self._step_count, 1)),
            "light_state": int(self.fsm.light_state),
            "phase": int(self.fsm.current_phase),
            "phase_elapsed": self.fsm.phase_elapsed_time,
            "red_queue_wait_time": self.fsm.red_queue_wait_time,
            "switched": switched,
            "forced_switch": forced_switch,
            "total_switches": self.fsm.total_switches,
            "forced_starvation_switches": self.fsm.forced_starvation_switches,
            "scenario": self._active_scenario_name,
            **fair_metrics,
        }
        return obs, float(reward), terminated, truncated, info
