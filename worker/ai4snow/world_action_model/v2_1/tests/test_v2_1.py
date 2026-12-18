from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

V21_DIR = Path(__file__).resolve().parents[1]
V1_DIR = V21_DIR.parent / "v1"
ROOT_DIR = V21_DIR.parent
sys.path[:0] = [str(V21_DIR), str(V1_DIR), str(ROOT_DIR)]

from models_v1 import ChunkActionConditionedDynamics
from posterior import (
    deterministic_percentile_cases,
    deterministic_shuffle,
    farthest_token_mapping,
    posterior_action_tokens,
    prior_topk_metrics,
    replace_with_wrong_action,
)


class SpyEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__(); self.seen_future: torch.Tensor | None = None

    def forward(self, past: torch.Tensor, future: torch.Tensor):
        self.seen_future = future.clone()
        latent = future[:, :3, :2]
        return latent, past[:, -1, :2], latent


class IndexQuantizer(nn.Module):
    def forward(self, latent: torch.Tensor):
        return {"indices": (latent[:, 0] > 0).long()}


def test_posterior_future_access_is_explicit() -> None:
    encoder = SpyEncoder(); past = torch.zeros(2, 30, 2); future = torch.ones(2, 15, 2)
    tokens = posterior_action_tokens(past, future, encoder, IndexQuantizer())
    assert encoder.seen_future is not None and torch.equal(encoder.seen_future, future)
    assert tokens.shape == (2, 3)


def test_dynamics_has_no_future_interface() -> None:
    assert tuple(inspect.signature(ChunkActionConditionedDynamics.forward).parameters) == ("self", "past", "action_tokens")


def test_posterior_bottleneck_returns_token_ids_only() -> None:
    tokens = posterior_action_tokens(torch.zeros(1, 30, 2), torch.ones(1, 15, 2), SpyEncoder(), IndexQuantizer())
    assert tokens.dtype == torch.long and tokens.ndim == 2 and tokens.shape[1] == 3


def test_shuffled_action_is_deterministic_and_count_preserving() -> None:
    tokens = np.arange(30, dtype=np.int64).reshape(10, 3) % 16
    first, permutation_first = deterministic_shuffle(tokens, 20260824)
    second, permutation_second = deterministic_shuffle(tokens, 20260824)
    np.testing.assert_array_equal(first, second); np.testing.assert_array_equal(permutation_first, permutation_second)
    np.testing.assert_array_equal(np.sort(first, axis=0), np.sort(tokens, axis=0))
    assert not np.array_equal(first, tokens)


def test_wrong_action_replacement_uses_farthest_different_token() -> None:
    effects = np.asarray([[0.0], [1.0], [3.0]])
    mapping = farthest_token_mapping(effects)
    np.testing.assert_array_equal(mapping, [2, 2, 0])
    tokens = np.asarray([[0, 1, 2]])
    wrong = replace_with_wrong_action(tokens, mapping)
    assert np.all(wrong != tokens)


def test_prior_topk_metrics_are_exact() -> None:
    logits = np.asarray([[[4.0, 3.0, 2.0, 1.0], [1.0, 4.0, 3.0, 2.0]]])
    target = np.asarray([[0, 2]])
    metrics = prior_topk_metrics(logits, target)
    assert metrics["top1_accuracy"] == 0.5
    assert metrics["top3_accuracy"] == 1.0 and metrics["top5_accuracy"] == 1.0
    assert metrics["mean_posterior_rank"] == 1.5 and metrics["nll"] > 0


def test_deterministic_evaluation_case_selection() -> None:
    scores = np.linspace(0.0, 1.0, 20); starts = np.arange(20) * 3
    assert deterministic_percentile_cases(scores, starts) == deterministic_percentile_cases(scores, starts)
    assert [item["percentile"] for item in deterministic_percentile_cases(scores, starts)] == [20, 50, 80]
