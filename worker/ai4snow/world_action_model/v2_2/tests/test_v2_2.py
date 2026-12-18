from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

V22_DIR = Path(__file__).resolve().parents[1]
V21_DIR = V22_DIR.parent / "v2_1"
V1_DIR = V22_DIR.parent / "v1"
ROOT_DIR = V22_DIR.parent
sys.path[:0] = [str(V22_DIR), str(V21_DIR), str(V1_DIR), str(ROOT_DIR)]

from rollout import (
    HORIZONS,
    action_gain,
    autoregressive_oracle_rollout,
    autoregressive_past_only_rollout,
    autoregressive_prior_rollout,
    autoregressive_topk_mixture_rollout,
    autoregressive_uncertainty_gated_rollout,
    deterministic_percentile_cases,
    extract_oracle_tokens,
    horizon_slices,
    joint_topk_action_sequences,
)


class PastDynamics(nn.Module):
    def __init__(self) -> None:
        super().__init__(); self.inputs: list[torch.Tensor] = []
    def forward(self, past: torch.Tensor) -> torch.Tensor:
        self.inputs.append(past.clone()); return torch.ones((len(past), 15, past.shape[-1])) * len(self.inputs)


class ActionDynamics(nn.Module):
    def forward(self, past: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        return torch.ones((len(past), 15, past.shape[-1])) * (tokens[:, :1, None].float() + 1)


class Predictor(nn.Module):
    def forward(self, past: torch.Tensor) -> torch.Tensor:
        return torch.zeros((len(past), 3, 16))


class Encoder(nn.Module):
    def forward(self, past: torch.Tensor, future: torch.Tensor):
        latent = future[:, :3, :2]; return latent, past[:, -1, :2], latent


class Quantizer(nn.Module):
    def forward(self, latent: torch.Tensor):
        return {"indices": (latent[:, 0] > 0).long()}


def test_horizon_indexing() -> None:
    assert HORIZONS == (15, 30, 45, 60)
    assert [horizon_slices()[value].stop for value in HORIZONS] == list(HORIZONS)


def test_autoregressive_past_only_rollout_updates_context() -> None:
    model = PastDynamics(); output = autoregressive_past_only_rollout(torch.zeros(2, 30, 4), model, 4)
    assert output.shape == (2, 60, 4) and torch.all(model.inputs[1][:, -15:] == 1)


def test_oracle_posterior_token_only_leakage_boundary() -> None:
    assert tuple(inspect.signature(autoregressive_oracle_rollout).parameters) == ("past", "oracle_tokens", "dynamics")
    trajectory = torch.ones(2, 90, 2); tokens = extract_oracle_tokens(trajectory, Encoder(), Quantizer(), 4)
    assert tokens.shape == (2, 4, 3) and tokens.dtype == torch.long


def test_prior_has_no_future_access() -> None:
    assert tuple(inspect.signature(autoregressive_prior_rollout).parameters) == ("past", "predictor", "dynamics", "steps")


def test_two_second_rollout_shape() -> None:
    past = torch.zeros(3, 30, 4); tokens = torch.zeros(3, 4, 3, dtype=torch.long)
    assert autoregressive_oracle_rollout(past, tokens, ActionDynamics()).shape == (3, 60, 4)


def test_deterministic_case_selection() -> None:
    scores = np.linspace(0, 1, 25); starts = np.arange(25) * 3
    assert deterministic_percentile_cases(scores, starts) == deterministic_percentile_cases(scores, starts)


def test_gain_vs_horizon_metric_direction() -> None:
    past = {"normalized_pose_error": 2.0, "joint_angle_mae_deg": 10.0, "velocity_error_per_s": 4.0, "future_trajectory_correlation": 0.5}
    posterior = {"normalized_pose_error": 1.0, "joint_angle_mae_deg": 8.0, "velocity_error_per_s": 5.0, "future_trajectory_correlation": 0.6}
    result = action_gain(past, posterior)
    assert result["better_metric_count"] == 3 and result["absolute_gain"]["velocity_error_per_s"] == -1.0


def test_joint_top3_mixture_and_gate_shapes() -> None:
    logits = torch.zeros(2, 3, 16); logits[..., 0] = 3; logits[..., 1] = 2; logits[..., 2] = 1
    actions, weights, uncertainty = joint_topk_action_sequences(logits, 3)
    assert actions.shape == (2, 3, 3) and weights.shape == (2, 3)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
    class FixedPredictor(nn.Module):
        def forward(self, past: torch.Tensor) -> torch.Tensor: return logits[:len(past)]
    mixture, _, _, _ = autoregressive_topk_mixture_rollout(torch.zeros(2, 30, 4), FixedPredictor(), ActionDynamics(), 4)
    gated, decision, _ = autoregressive_uncertainty_gated_rollout(torch.zeros(2, 30, 4), FixedPredictor(), ActionDynamics(), PastDynamics(), {"max_normalized_entropy": 0.85, "min_top1_probability": 0.20, "min_top1_top2_margin": 0.05}, 4)
    assert mixture.shape == gated.shape == (2, 60, 4) and decision.shape == (2, 4)
    assert set(uncertainty) == {"normalized_entropy", "top1_probability", "top1_top2_margin", "selected_joint_probability_mass"}
