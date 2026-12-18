from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

V2_DIR = Path(__file__).resolve().parents[1]
V1_DIR = V2_DIR.parent / "v1"
ROOT_DIR = V2_DIR.parent
sys.path[:0] = [str(V2_DIR), str(V1_DIR), str(ROOT_DIR)]

from models_v1 import ChunkActionConditionedDynamics, ChunkActionPredictor
from models_v2 import PastOnlyDynamics
from probing import action_sensitivity, autoregressive_rollout, counterfactual_token_replacement, normalized_transition_matrix


def test_no_future_leakage_interfaces() -> None:
    assert tuple(inspect.signature(ChunkActionPredictor.forward).parameters) == ("self", "past")
    assert tuple(inspect.signature(autoregressive_rollout).parameters) == ("past", "predictor", "dynamics", "steps")


def test_action_ablation_is_past_only_and_parameter_matched() -> None:
    action = ChunkActionConditionedDynamics(131)
    past_only = PastOnlyDynamics(131)
    assert tuple(inspect.signature(PastOnlyDynamics.forward).parameters) == ("self", "past")
    action_count = sum(parameter.numel() for parameter in action.parameters())
    past_count = sum(parameter.numel() for parameter in past_only.parameters())
    assert abs(action_count - past_count) / action_count < 0.01
    assert past_only(torch.randn(2, 30, 131)).shape == (2, 15, 131)


def test_counterfactual_token_replacement_changes_future() -> None:
    torch.manual_seed(7)
    dynamics = ChunkActionConditionedDynamics(8, codebook_size=16)
    futures = counterfactual_token_replacement(torch.randn(1, 30, 8), dynamics)
    assert futures.shape == (16, 15, 8)
    assert not torch.allclose(futures[0], futures[1])


def test_rollout_is_autoregressive() -> None:
    class Predictor(nn.Module):
        def forward(self, past: torch.Tensor) -> torch.Tensor:
            return torch.zeros((len(past), 3, 2), device=past.device)
    class Dynamics(nn.Module):
        def __init__(self) -> None:
            super().__init__(); self.inputs: list[torch.Tensor] = []
        def forward(self, past: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
            self.inputs.append(past.clone()); return torch.ones((len(past), 15, past.shape[-1]), device=past.device) * len(self.inputs)
    dynamics = Dynamics(); past = torch.zeros(1, 30, 4)
    rollout, tokens = autoregressive_rollout(past, Predictor(), dynamics, steps=2)
    assert rollout.shape == (1, 30, 4) and tokens.shape == (1, 2, 3)
    assert torch.all(dynamics.inputs[1][:, -15:] == 1.0)


def test_transition_matrix_normalization() -> None:
    counts, probabilities = normalized_transition_matrix([np.asarray([0, 0, 1]), np.asarray([1, 0])], 2)
    np.testing.assert_array_equal(counts, [[1, 1], [1, 0]])
    np.testing.assert_allclose(probabilities.sum(axis=1), [1.0, 1.0])


def test_action_sensitivity_metric() -> None:
    futures = np.zeros((3, 2, 34), dtype=np.float32); futures[1] = 1.0; futures[2] = 2.0
    sensitivity = action_sensitivity(futures)
    assert sensitivity["mean_pairwise_future_rms"] > 0
    assert sensitivity["max_pairwise_future_rms"] == 2.0
