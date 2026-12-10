"""Export a trained Stable-Baselines3 DQN policy to lightweight ONNX (`policy.onnx`)
and verify numerical equivalence with ONNX Runtime for TOPST edge deployment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from stable_baselines3 import DQN

from .signal_fsm import OBS_DIM

DEFAULT_SB3_PATH = Path(__file__).resolve().parent.parent / "models" / "dqn_traffic.zip"
DEFAULT_ONNX_PATH = Path(__file__).resolve().parent.parent / "models" / "policy.onnx"


class QNetworkWrapper(nn.Module):
    """Clean PyTorch wrapper outputting raw Q-values [batch, 2] from SB3 DQN q_net."""

    def __init__(self, q_net: nn.Module) -> None:
        super().__init__()
        self.q_net = q_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.q_net(obs)


def export_dqn_to_onnx(
    sb3_model_path: str | Path = DEFAULT_SB3_PATH,
    onnx_output_path: str | Path = DEFAULT_ONNX_PATH,
    opset: int = 17,
    verify_samples: int = 200,
) -> Path:
    """Load an SB3 DQN `.zip`, export its Q-network to ONNX, and verify parity."""
    sb3_path = Path(sb3_model_path)
    out_path = Path(onnx_output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = DQN.load(str(sb3_path), device="cpu")
    obs_dim = int(model.observation_space.shape[0])
    if obs_dim != OBS_DIM:
        print(f"[ONNX Export] Warning: model obs_dim={obs_dim} differs from signal_fsm.OBS_DIM={OBS_DIM}")

    q_wrapper = QNetworkWrapper(model.q_net).eval()
    dummy_obs = torch.zeros((1, obs_dim), dtype=torch.float32)

    export_kwargs = dict(
        f=str(out_path),
        input_names=["obs"],
        output_names=["q_values"],
        dynamic_axes={"obs": {0: "batch_size"}, "q_values": {0: "batch_size"}},
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(q_wrapper, dummy_obs, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(q_wrapper, dummy_obs, **export_kwargs)

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    test_obs = rng.uniform(0.0, 1.0, size=(verify_samples, obs_dim)).astype(np.float32)
    test_obs[:, 4] = rng.integers(0, 2, size=verify_samples).astype(np.float32)

    with torch.no_grad():
        pt_q = q_wrapper(torch.from_numpy(test_obs)).numpy()
    ort_q = sess.run(["q_values"], {"obs": test_obs})[0]

    max_diff = float(np.max(np.abs(pt_q - ort_q)))
    action_match = float(np.mean(np.argmax(pt_q, axis=1) == np.argmax(ort_q, axis=1))) * 100.0
    file_kb = out_path.stat().st_size / 1024.0

    print(f"[ONNX Export] Saved: {out_path} ({file_kb:.1f} KB, obs_dim={obs_dim}, opset={opset})")
    print(f"[ONNX Verify] max_abs_diff={max_diff:.2e} | action_match={action_match:.1f}% ({verify_samples} samples)")
    if max_diff > 1e-4 or action_match < 99.9:
        raise RuntimeError(f"ONNX numerical verification failed: max_diff={max_diff}, match={action_match}%")

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SB3 DQN model to policy.onnx")
    parser.add_argument("--sb3-model", default=str(DEFAULT_SB3_PATH), help="Input SB3 .zip model path")
    parser.add_argument("--output", default=str(DEFAULT_ONNX_PATH), help="Output ONNX path")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    args = parser.parse_args()

    export_dqn_to_onnx(args.sb3_model, args.output, opset=args.opset)


if __name__ == "__main__":
    main()
