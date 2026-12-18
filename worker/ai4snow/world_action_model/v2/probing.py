"""无 future leakage 的 rollout、counterfactual 与 transition/sensitivity 公共函数。"""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def counterfactual_token_replacement(
    past: torch.Tensor,
    dynamics: torch.nn.Module,
    codebook_size: int = 16,
) -> torch.Tensor:
    """同一 past 下，将 A0..A15 分别重复到三个 future slots。"""
    if len(past) != 1:
        raise ValueError("counterfactual probing 每次要求单一 past case")
    repeated_past = past.expand(codebook_size, -1, -1)
    token_ids = torch.arange(codebook_size, device=past.device, dtype=torch.long)
    token_sequence = token_ids[:, None].expand(-1, 3)
    return dynamics(repeated_past, token_sequence)


@torch.no_grad()
def autoregressive_rollout(
    past: torch.Tensor,
    predictor: torch.nn.Module,
    dynamics: torch.nn.Module,
    steps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """仅用 predicted state + predicted action 滚动；API 没有 ground-truth future。"""
    current = past
    predicted_segments, predicted_tokens = [], []
    for _ in range(steps):
        tokens = predictor(current).argmax(dim=-1)
        segment = dynamics(current, tokens)
        predicted_tokens.append(tokens)
        predicted_segments.append(segment)
        current = torch.cat((current, segment), dim=1)[:, -past.shape[1]:]
    return torch.cat(predicted_segments, dim=1), torch.stack(predicted_tokens, dim=1)


def normalized_transition_matrix(tokens_by_video: list[np.ndarray], codebook_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    counts = np.zeros((codebook_size, codebook_size), dtype=np.int64)
    for tokens in tokens_by_video:
        values = np.asarray(tokens, dtype=np.int64).reshape(-1)
        for left, right in zip(values[:-1], values[1:]):
            counts[left, right] += 1
    row_sum = counts.sum(axis=1, keepdims=True)
    probabilities = np.divide(counts, row_sum, out=np.zeros_like(counts, dtype=np.float64), where=row_sum > 0)
    return counts, probabilities


def action_sensitivity(futures: np.ndarray) -> dict[str, float]:
    """futures=[A,T,D]；返回全 state 与 pose 的平均 pairwise RMS distance。"""
    values = np.asarray(futures, dtype=np.float64)
    if values.ndim != 3 or len(values) < 2:
        raise ValueError("futures 应为 [A,T,D] 且 A>=2")
    all_distances, pose_distances = [], []
    for left in range(len(values)):
        for right in range(left + 1, len(values)):
            all_distances.append(float(np.sqrt(np.mean((values[left] - values[right]) ** 2))))
            pose_distances.append(float(np.sqrt(np.mean((values[left, :, :34] - values[right, :, :34]) ** 2))))
    return {
        "mean_pairwise_future_rms": float(np.mean(all_distances)),
        "mean_pairwise_pose_rms": float(np.mean(pose_distances)),
        "max_pairwise_future_rms": float(np.max(all_distances)),
    }
