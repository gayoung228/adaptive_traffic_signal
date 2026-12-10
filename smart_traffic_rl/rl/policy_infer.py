"""Lightweight traffic signal policy inference module (TOPST edge-ready).

- `OnnxTrafficPolicy`: requires ONLY `numpy` and `onnxruntime` (zero PyTorch,
  zero Stable-Baselines3, zero Gazebo/ROS 2 dependencies).
- `SB3TrafficPolicy`: optional PyTorch/SB3 backend via lazy import.
- `FixedTimerPolicy`: fixed-cycle baseline controller for A/B comparison.
- `TrafficPolicyController`: combines any policy with `TrafficSignalFSM`
  (min_green=5s, yellow=2s, max_red_wait=25s anti-starvation) for closed-loop control.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from .signal_fsm import OBS_DIM, LightState, SignalConfig, SignalPhase, TrafficSignalFSM

DEFAULT_ONNX_PATH = Path(__file__).resolve().parent.parent / "models" / "policy.onnx"
DEFAULT_SB3_PATH = Path(__file__).resolve().parent.parent / "models" / "dqn_traffic.zip"


@dataclass
class PolicyStepOutput:
    """Result of one control tick."""

    action: int                         # 0 (keep) or 1 (switch)
    switched: bool                      # True if switch actually triggered yellow
    forced_by_fairness: bool            # True if anti-starvation max_red_wait forced switch
    light_state: LightState             # Low-level 4-state signal (NS/EW Green/Yellow)
    current_phase: SignalPhase          # High-level 0 (NS) / 1 (EW)
    phase_elapsed_time: float
    red_queue_wait_time: float          # Continuous seconds blocked direction has had waiting cars
    in_yellow: bool
    q_values: Optional[np.ndarray]      # Shape (2,) for DQN policies, None for fixed
    policy_ms: float


class BaseTrafficPolicy(ABC):
    """Abstract interface shared by ONNX DQN, SB3 DQN, and Fixed-Timer policies."""

    name: str = "base"

    @abstractmethod
    def predict(self, obs: np.ndarray) -> Tuple[int, Optional[np.ndarray]]:
        """Given 7-D normalized float32 state, return (action, optional q_values)."""


class FixedTimerPolicy(BaseTrafficPolicy):
    """Fixed-cycle traffic light baseline that switches after `green_duration` seconds."""

    def __init__(
        self,
        green_duration: float = 20.0,
        config: SignalConfig = SignalConfig(),
    ) -> None:
        self.green_duration = float(green_duration)
        self.config = config
        self.name = f"FIXED ({self.green_duration:.0f}s)"

    def predict(self, obs: np.ndarray) -> Tuple[int, Optional[np.ndarray]]:
        elapsed = float(obs[5]) * self.config.max_green_time
        action = 1 if elapsed >= self.green_duration - 1e-6 else 0
        return action, None


class OnnxTrafficPolicy(BaseTrafficPolicy):
    """Pure NumPy + ONNX Runtime DQN policy for fast CPU / TOPST edge deployment."""

    def __init__(
        self,
        onnx_path: str | Path = DEFAULT_ONNX_PATH,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(
                f"ONNX policy not found at {self.onnx_path}. Run `python -m rl.train` first."
            )
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_options,
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.obs_dim = int(self.session.get_inputs()[0].shape[1])
        self.name = "RL-DQN (ONNX)"

    def predict(self, obs: np.ndarray) -> Tuple[int, Optional[np.ndarray]]:
        arr = np.asarray(obs, dtype=np.float32).reshape(-1)
        if arr.size != self.obs_dim:
            raise ValueError(
                f"Observation dim mismatch: policy.onnx expects {self.obs_dim}, got {arr.size}. "
                f"Re-train/re-export policy.onnx after changing OBS_DIM."
            )
        x = arr.reshape(1, self.obs_dim)
        q_vals = self.session.run([self.output_name], {self.input_name: x})[0][0]
        action = int(np.argmax(q_vals))
        return action, np.asarray(q_vals, dtype=np.float32)


class SB3TrafficPolicy(BaseTrafficPolicy):
    """Stable-Baselines3 PyTorch DQN policy wrapper (optional non-edge backend)."""

    def __init__(self, model_path: str | Path = DEFAULT_SB3_PATH, device: str = "cpu") -> None:
        import torch
        from stable_baselines3 import DQN

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"SB3 DQN model not found at {self.model_path}. Run `python -m rl.train` first."
            )
        self._torch = torch
        self.model = DQN.load(str(self.model_path), device=device)
        self.obs_dim = int(self.model.observation_space.shape[0])
        self.name = "RL-DQN (SB3)"

    def predict(self, obs: np.ndarray) -> Tuple[int, Optional[np.ndarray]]:
        arr = np.asarray(obs, dtype=np.float32).reshape(-1)
        if arr.size != self.obs_dim:
            raise ValueError(
                f"Observation dim mismatch: SB3 model expects {self.obs_dim}, got {arr.size}."
            )
        obs_t = self._torch.as_tensor(arr.reshape(1, self.obs_dim), device=self.model.device)
        with self._torch.no_grad():
            q_vals = self.model.q_net(obs_t).cpu().numpy()[0]
        action = int(np.argmax(q_vals))
        return action, np.asarray(q_vals, dtype=np.float32)


class TrafficPolicyController:
    """Closed-loop controller pairing a policy with the fairness-guarded TrafficSignalFSM."""

    def __init__(
        self,
        policy: BaseTrafficPolicy,
        config: SignalConfig = SignalConfig(),
        decision_interval: float = 1.0,
        initial_phase: SignalPhase = SignalPhase.NS_GREEN,
    ) -> None:
        self.policy = policy
        self.config = config
        self.decision_interval = float(decision_interval)
        self.fsm = TrafficSignalFSM(config=config, initial_phase=initial_phase)
        self._decision_accum: float = 0.0
        self._last_action: int = 0
        self._last_q_values: Optional[np.ndarray] = None
        self._last_policy_ms: float = 0.0

    def reset(self, initial_phase: SignalPhase = SignalPhase.NS_GREEN) -> None:
        self.fsm.reset(initial_phase=initial_phase)
        self._decision_accum = 0.0
        self._last_action = 0
        self._last_q_values = None
        self._last_policy_ms = 0.0

    def update(self, lane_counts: Sequence[float], dt: float) -> PolicyStepOutput:
        """Advance signal FSM & red-wait timer by `dt` seconds and query policy."""
        self.fsm.advance(dt)
        self.fsm.update_red_wait(lane_counts, dt)
        self._decision_accum += dt

        switched = False
        forced_by_fairness = False

        if self.fsm.must_switch_for_fairness:
            # Hard anti-starvation safety trigger: never let blocked cars wait indefinitely
            switched = self.fsm.request_action(1, forced_by_fairness=True)
            forced_by_fairness = switched
            self._last_action = 1
            self._decision_accum = 0.0
        elif self._decision_accum >= self.decision_interval - 1e-6:
            self._decision_accum = 0.0
            if self.fsm.can_switch:
                obs = self.fsm.encode_state(lane_counts)
                t0 = time.perf_counter()
                action, q_vals = self.policy.predict(obs)
                self._last_policy_ms = (time.perf_counter() - t0) * 1000.0
                self._last_action = int(action)
                self._last_q_values = q_vals
                if self._last_action == 1:
                    switched = self.fsm.request_action(1)
            else:
                self._last_action = 0

        return PolicyStepOutput(
            action=self._last_action,
            switched=switched,
            forced_by_fairness=forced_by_fairness,
            light_state=self.fsm.light_state,
            current_phase=self.fsm.current_phase,
            phase_elapsed_time=self.fsm.phase_elapsed_time,
            red_queue_wait_time=self.fsm.red_queue_wait_time,
            in_yellow=self.fsm.in_yellow,
            q_values=self._last_q_values,
            policy_ms=self._last_policy_ms,
        )
