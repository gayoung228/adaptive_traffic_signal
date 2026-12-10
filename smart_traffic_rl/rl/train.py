"""Train a fairness-aware Stable-Baselines3 DQN traffic signal controller on
FastIntersectionEnv, benchmark per-vehicle waiting time & directional passage
fairness against Fixed-Timer, and export `models/policy.onnx`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from .export_onnx import export_dqn_to_onnx
from .fast_env import FastIntersectionEnv
from .policy_infer import BaseTrafficPolicy, FixedTimerPolicy, OnnxTrafficPolicy
from .signal_fsm import SignalConfig

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_SB3_PATH = MODELS_DIR / "dqn_traffic.zip"
DEFAULT_ONNX_PATH = MODELS_DIR / "policy.onnx"


def evaluate_policy_on_scenario(
    policy: BaseTrafficPolicy,
    scenario: str,
    episodes: int = 5,
    episode_seconds: int = 300,
    signal_config: SignalConfig = SignalConfig(),
    base_seed: int = 1000,
) -> Dict[str, float]:
    """Evaluate any BaseTrafficPolicy deterministically on per-vehicle wait & fairness metrics."""
    wait_per_veh: List[float] = []
    delay_per_veh: List[float] = []
    max_waits: List[float] = []
    p95_waits: List[float] = []
    ns_pass_rates: List[float] = []
    ew_pass_rates: List[float] = []
    pass_gaps: List[float] = []
    fairness_idxs: List[float] = []
    queue_means: List[float] = []
    returns: List[float] = []
    throughputs: List[float] = []
    switches: List[float] = []
    forced_sw: List[float] = []

    for ep in range(episodes):
        env = FastIntersectionEnv(
            scenario=scenario,
            episode_seconds=episode_seconds,
            decision_dt=1.0,  # Evaluate at 1s decision granularity (matches live Gazebo demo)
            signal_config=signal_config,
            obs_noise_prob=0.0,
            seed=base_seed + ep,
        )
        obs, _ = env.reset(seed=base_seed + ep)
        ep_ret = 0.0
        done = False
        info: Dict[str, float] = {}
        while not done:
            action, _ = policy.predict(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_ret += reward
            done = terminated or truncated

        wait_per_veh.append(float(info["mean_wait_per_vehicle"]))
        delay_per_veh.append(float(info["mean_delay_per_vehicle"]))
        max_waits.append(float(info["max_wait_vehicle"]))
        p95_waits.append(float(info["p95_wait_vehicle"]))
        ns_pass_rates.append(float(info["ns_pass_rate"]))
        ew_pass_rates.append(float(info["ew_pass_rate"]))
        pass_gaps.append(float(info["pass_rate_gap"]))
        fairness_idxs.append(float(info["fairness_index"]))
        queue_means.append(float(info["mean_waiting"]))
        returns.append(float(ep_ret))
        throughputs.append(float(info["throughput"]))
        switches.append(float(info["total_switches"]))
        forced_sw.append(float(info["forced_starvation_switches"]))

    return {
        "mean_wait_per_vehicle": float(np.mean(wait_per_veh)),
        "mean_delay_per_vehicle": float(np.mean(delay_per_veh)),
        "max_wait_vehicle": float(np.mean(max_waits)),
        "p95_wait_vehicle": float(np.mean(p95_waits)),
        "ns_pass_rate": float(np.mean(ns_pass_rates)),
        "ew_pass_rate": float(np.mean(ew_pass_rates)),
        "pass_rate_gap": float(np.mean(pass_gaps)),
        "fairness_index": float(np.mean(fairness_idxs)),
        "mean_waiting": float(np.mean(queue_means)),
        "mean_return": float(np.mean(returns)),
        "mean_throughput": float(np.mean(throughputs)),
        "mean_switches": float(np.mean(switches)),
        "mean_forced_switches": float(np.mean(forced_sw)),
    }


class _SB3InlineWrapper(BaseTrafficPolicy):
    def __init__(self, model: DQN) -> None:
        self.model = model
        self.name = "DQN-Eval"

    def predict(self, obs: np.ndarray) -> Tuple[int, None]:
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action), None


class BestFairMultiScenarioCallback(BaseCallback):
    """Selects the best DQN checkpoint using a fairness-constrained per-vehicle
    waiting-time objective across balanced, asymmetric, and shifting traffic:

        score = mean_wait_per_vehicle + 15.0 * pass_rate_gap + 0.15 * max(0, max_wait - max_red_wait)

    This prevents saving unfair policies that reduce queue averages by starving
    the low-volume cross street.
    """

    def __init__(
        self,
        save_path: Path,
        signal_config: SignalConfig = SignalConfig(),
        eval_freq: int = 8_000,
        eval_scenarios: Tuple[str, ...] = ("balanced", "asymmetric_ns", "asymmetric_ew", "shifting"),
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.save_path = save_path
        self.signal_config = signal_config
        self.eval_freq = eval_freq
        self.eval_scenarios = eval_scenarios
        self.best_score = float("inf")
        self.best_wait_per_veh = float("inf")

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        wrapper = _SB3InlineWrapper(self.model)
        per_veh_waits = []
        max_waits = []
        gaps = []
        fair_idxs = []
        switches = []

        for sc in self.eval_scenarios:
            stats = evaluate_policy_on_scenario(
                wrapper,
                sc,
                episodes=3,
                signal_config=self.signal_config,
                base_seed=5000,
            )
            per_veh_waits.append(stats["mean_wait_per_vehicle"])
            max_waits.append(stats["max_wait_vehicle"])
            gaps.append(stats["pass_rate_gap"])
            fair_idxs.append(stats["fairness_index"])
            switches.append(stats["mean_switches"])

        avg_veh_wait = float(np.mean(per_veh_waits))
        avg_max_wait = float(np.mean(max_waits))
        avg_gap = float(np.mean(gaps))
        avg_fair = float(np.mean(fair_idxs))
        avg_sw = float(np.mean(switches))

        tail_excess = max(0.0, avg_max_wait - self.signal_config.max_red_wait_time)
        score = avg_veh_wait + 15.0 * avg_gap + 0.15 * tail_excess

        if self.verbose:
            detail = " | ".join(f"{sc}:{w:.1f}s" for sc, w in zip(self.eval_scenarios, per_veh_waits))
            print(
                f"[Eval @ {self.num_timesteps:>6d}] wait/veh={avg_veh_wait:5.2f}s | "
                f"maxW={avg_max_wait:4.1f}s | passGap={avg_gap:.3f} | jain={avg_fair:.3f} | "
                f"sw={avg_sw:4.1f} ({detail})"
            )

        if score < self.best_score:
            self.best_score = score
            self.best_wait_per_veh = avg_veh_wait
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.save_path))
            if self.verbose:
                print(f"  -> New best fair model saved (score={score:.2f}, wait/veh={avg_veh_wait:.2f}s)")
        return True


def train(
    timesteps: int = 80_000,
    seed: int = 42,
    sb3_out: Path = DEFAULT_SB3_PATH,
    onnx_out: Path = DEFAULT_ONNX_PATH,
    fixed_green: float = 20.0,
    max_red_wait: float = 25.0,
    device: str = "cpu",
) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    signal_cfg = SignalConfig(
        min_green_time=5.0,
        yellow_time=2.0,
        max_red_wait_time=max_red_wait,
        enforce_max_red_wait=True,
    )

    train_env = Monitor(
        FastIntersectionEnv(
            scenario="random_domain",
            episode_seconds=300,
            decision_dt=3.0,
            signal_config=signal_cfg,
            obs_noise_prob=0.04,
            seed=seed,
        )
    )

    model = DQN(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=4e-4,
        buffer_size=80_000,
        learning_starts=2_500,
        batch_size=128,
        tau=1.0,  # Hard target sync every target_update_interval steps
        gamma=0.96,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=500,
        exploration_fraction=0.45,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.04,
        policy_kwargs={"net_arch": [128, 128]},
        seed=seed,
        device=device,
        verbose=0,
    )

    eval_cb = BestFairMultiScenarioCallback(
        save_path=sb3_out,
        signal_config=signal_cfg,
        eval_freq=8_000,
        verbose=1,
    )

    print(
        f"=== Training Fair Per-Vehicle-Wait DQN ({timesteps:,} steps, device={model.device}, "
        f"max_red_wait={max_red_wait:.0f}s) ==="
    )
    t0 = time.perf_counter()
    model.learn(total_timesteps=timesteps, callback=eval_cb, progress_bar=False)
    elapsed = time.perf_counter() - t0
    print(
        f"=== Training completed in {elapsed:.1f}s "
        f"(best wait/veh={eval_cb.best_wait_per_veh:.2f}s, score={eval_cb.best_score:.2f}) ==="
    )

    if not sb3_out.exists():
        model.save(str(sb3_out))

    export_dqn_to_onnx(sb3_out, onnx_out)

    fixed_policy = FixedTimerPolicy(green_duration=fixed_green, config=signal_cfg)
    onnx_policy = OnnxTrafficPolicy(onnx_out)

    scenarios = ("balanced", "asymmetric_ns", "asymmetric_ew", "shifting")
    print("\n=== Fair Per-Vehicle Wait Benchmark: Fixed-Timer vs DQN (ONNX) (5 eps x 300s) ===")
    print(
        f"{'Scenario':<14} | {'Fix W/V':>7} | {'DQN W/V':>7} | {'Reduct':>7} | "
        f"{'MaxW F->D':>11} | {'DQN NS/EW%':>11} | {'Jain F->D':>11}"
    )
    print("-" * 86)
    for sc in scenarios:
        f_st = evaluate_policy_on_scenario(fixed_policy, sc, episodes=5, signal_config=signal_cfg, base_seed=2000)
        d_st = evaluate_policy_on_scenario(onnx_policy, sc, episodes=5, signal_config=signal_cfg, base_seed=2000)
        red = (f_st["mean_wait_per_vehicle"] - d_st["mean_wait_per_vehicle"]) / max(f_st["mean_wait_per_vehicle"], 1e-6) * 100.0
        print(
            f"{sc:<14} | {f_st['mean_wait_per_vehicle']:6.2f}s | {d_st['mean_wait_per_vehicle']:6.2f}s | "
            f"{red:+6.1f}% | {f_st['max_wait_vehicle']:4.1f}->{d_st['max_wait_vehicle']:4.1f}s | "
            f"{d_st['ns_pass_rate']*100:4.0f}%/{d_st['ew_pass_rate']*100:4.0f}% | "
            f"{f_st['fairness_index']:.2f}->{d_st['fairness_index']:.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fair per-vehicle-wait DQN and export ONNX")
    parser.add_argument("--timesteps", type=int, default=80_000, help="Total DQN training timesteps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--sb3-out", default=str(DEFAULT_SB3_PATH), help="Output SB3 model path")
    parser.add_argument("--onnx-out", default=str(DEFAULT_ONNX_PATH), help="Output ONNX policy path")
    parser.add_argument("--fixed-green", type=float, default=20.0, help="Fixed-timer green duration (s)")
    parser.add_argument("--max-red-wait", type=float, default=25.0, help="Anti-starvation max red wait cap (s)")
    parser.add_argument("--device", default="cpu", help="PyTorch device (cpu, cuda, auto)")
    args = parser.parse_args()

    train(
        timesteps=args.timesteps,
        seed=args.seed,
        sb3_out=Path(args.sb3_out),
        onnx_out=Path(args.onnx_out),
        fixed_green=args.fixed_green,
        max_red_wait=args.max_red_wait,
        device=args.device,
    )


if __name__ == "__main__":
    main()
