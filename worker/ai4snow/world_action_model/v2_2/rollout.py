"""Thin, leakage-auditable rollout helpers for Ski-WAM v2.2."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import torch


BLOCK_FRAMES = 15
CONTEXT_FRAMES = 30
HORIZONS = (15, 30, 45, 60)


def horizon_slices() -> dict[int, slice]:
    return {frames: slice(0, frames) for frames in HORIZONS}


@torch.no_grad()
def autoregressive_past_only_rollout(past: torch.Tensor, dynamics: torch.nn.Module, steps: int = 4) -> torch.Tensor:
    context = past; futures = []
    for _ in range(steps):
        block = dynamics(context); futures.append(block); context = torch.cat((context, block), dim=1)[:, -CONTEXT_FRAMES:]
    return torch.cat(futures, dim=1)


@torch.no_grad()
def autoregressive_prior_rollout(
    past: torch.Tensor, predictor: torch.nn.Module, dynamics: torch.nn.Module, steps: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deployable route: interface contains no future argument."""
    context = past; futures, tokens = [], []
    for _ in range(steps):
        action = predictor(context).argmax(dim=-1); block = dynamics(context, action)
        futures.append(block); tokens.append(action); context = torch.cat((context, block), dim=1)[:, -CONTEXT_FRAMES:]
    return torch.cat(futures, dim=1), torch.stack(tokens, dim=1)


def joint_topk_action_sequences(logits: torch.Tensor, k: int = 3) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Top-k complete three-slot sequences under the factorized Action Prior."""
    if logits.ndim != 3 or logits.shape[1] != 3:
        raise ValueError("logits must have shape [B,3,K]")
    log_probability = torch.log_softmax(logits, dim=-1); probability = log_probability.exp()
    slot_logp, slot_token = torch.topk(log_probability, min(k, logits.shape[-1]), dim=-1)
    choices = torch.cartesian_prod(*([torch.arange(slot_token.shape[-1], device=logits.device)] * 3))
    candidate_tokens = torch.stack([slot_token[:, slot, choices[:, slot]] for slot in range(3)], dim=-1)
    candidate_logp = torch.stack([slot_logp[:, slot, choices[:, slot]] for slot in range(3)], dim=-1).sum(dim=-1)
    selected_logp, selected_index = torch.topk(candidate_logp, k, dim=-1)
    selected_tokens = candidate_tokens.gather(1, selected_index[..., None].expand(-1, -1, 3))
    weights = torch.softmax(selected_logp, dim=-1)
    sorted_probability = torch.sort(probability, dim=-1, descending=True).values
    entropy = -(probability * log_probability).sum(dim=-1) / np.log(logits.shape[-1])
    uncertainty = {
        "normalized_entropy": entropy.mean(dim=1),
        "top1_probability": sorted_probability[:, :, 0].mean(dim=1),
        "top1_top2_margin": (sorted_probability[:, :, 0] - sorted_probability[:, :, 1]).mean(dim=1),
        "selected_joint_probability_mass": selected_logp.exp().sum(dim=-1),
    }
    return selected_tokens, weights, uncertainty


@torch.no_grad()
def autoregressive_topk_mixture_rollout(
    past: torch.Tensor, predictor: torch.nn.Module, dynamics: torch.nn.Module, steps: int = 4, k: int = 3
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    context = past; futures, sequences, weights, uncertainty_rows = [], [], [], []
    for _ in range(steps):
        actions, action_weights, uncertainty = joint_topk_action_sequences(predictor(context), k)
        candidates = torch.stack([dynamics(context, actions[:, rank]) for rank in range(k)], dim=1)
        block = (candidates * action_weights[:, :, None, None]).sum(dim=1)
        futures.append(block); sequences.append(actions); weights.append(action_weights); uncertainty_rows.append(uncertainty)
        context = torch.cat((context, block), dim=1)[:, -CONTEXT_FRAMES:]
    stacked_uncertainty = {key: torch.stack([row[key] for row in uncertainty_rows], dim=1) for key in uncertainty_rows[0]}
    return torch.cat(futures, dim=1), torch.stack(sequences, dim=1), torch.stack(weights, dim=1), stacked_uncertainty


@torch.no_grad()
def autoregressive_best_of_topk_rollout(
    past: torch.Tensor, ground_truth_future: torch.Tensor, predictor: torch.nn.Module, dynamics: torch.nn.Module, steps: int = 4, k: int = 3
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analysis upper bound: Ground Truth selects one of the Prior Top-k futures."""
    context = past; futures, selected_ranks = [], []
    for step in range(steps):
        actions, _, _ = joint_topk_action_sequences(predictor(context), k)
        candidates = torch.stack([dynamics(context, actions[:, rank]) for rank in range(k)], dim=1)
        target = ground_truth_future[:, step * BLOCK_FRAMES:(step + 1) * BLOCK_FRAMES]
        pose_error = (candidates[..., :34] - target[:, None, :, :34]).reshape(len(past), k, BLOCK_FRAMES, 17, 2).pow(2).sum(dim=-1).sqrt().mean(dim=(2, 3))
        rank = pose_error.argmin(dim=1); block = candidates[torch.arange(len(past), device=past.device), rank]
        futures.append(block); selected_ranks.append(rank); context = torch.cat((context, block), dim=1)[:, -CONTEXT_FRAMES:]
    return torch.cat(futures, dim=1), torch.stack(selected_ranks, dim=1)


@torch.no_grad()
def autoregressive_uncertainty_gated_rollout(
    past: torch.Tensor,
    predictor: torch.nn.Module,
    action_dynamics: torch.nn.Module,
    past_dynamics: torch.nn.Module,
    thresholds: dict[str, float],
    steps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    context = past; futures, gate_rows, uncertainty_rows = [], [], []
    for _ in range(steps):
        actions, weights, uncertainty = joint_topk_action_sequences(predictor(context), 3)
        candidates = torch.stack([action_dynamics(context, actions[:, rank]) for rank in range(3)], dim=1)
        mixture = (candidates * weights[:, :, None, None]).sum(dim=1); fallback = past_dynamics(context)
        gate = ((uncertainty["normalized_entropy"] <= thresholds["max_normalized_entropy"]) & (uncertainty["top1_probability"] >= thresholds["min_top1_probability"]) & (uncertainty["top1_top2_margin"] >= thresholds["min_top1_top2_margin"]))
        block = torch.where(gate[:, None, None], mixture, fallback)
        futures.append(block); gate_rows.append(gate); uncertainty_rows.append(uncertainty); context = torch.cat((context, block), dim=1)[:, -CONTEXT_FRAMES:]
    stacked_uncertainty = {key: torch.stack([row[key] for row in uncertainty_rows], dim=1) for key in uncertainty_rows[0]}
    return torch.cat(futures, dim=1), torch.stack(gate_rows, dim=1), stacked_uncertainty


@torch.no_grad()
def autoregressive_oracle_rollout(
    past: torch.Tensor, oracle_tokens: torch.Tensor, dynamics: torch.nn.Module
) -> torch.Tensor:
    """Dynamics sees only predicted/current state and pre-extracted discrete IDs."""
    if oracle_tokens.ndim != 3 or oracle_tokens.shape[2] != 3:
        raise ValueError("oracle_tokens must have shape [B,steps,3]")
    context = past; futures = []
    for step in range(oracle_tokens.shape[1]):
        block = dynamics(context, oracle_tokens[:, step]); futures.append(block)
        context = torch.cat((context, block), dim=1)[:, -CONTEXT_FRAMES:]
    return torch.cat(futures, dim=1)


@torch.no_grad()
def extract_oracle_tokens(
    ground_truth_trajectory: torch.Tensor,
    encoder: torch.nn.Module,
    quantizer: torch.nn.Module,
    steps: int = 4,
) -> torch.Tensor:
    """Use real past/future blocks only inside the frozen posterior bottleneck."""
    from posterior import posterior_action_tokens

    required = CONTEXT_FRAMES + steps * BLOCK_FRAMES
    if ground_truth_trajectory.shape[1] < required:
        raise ValueError(f"ground_truth_trajectory needs at least {required} frames")
    tokens = []
    for step in range(steps):
        offset = step * BLOCK_FRAMES
        posterior_past = ground_truth_trajectory[:, offset:offset + CONTEXT_FRAMES]
        posterior_future = ground_truth_trajectory[:, offset + CONTEXT_FRAMES:offset + CONTEXT_FRAMES + BLOCK_FRAMES]
        tokens.append(posterior_action_tokens(posterior_past, posterior_future, encoder, quantizer))
    return torch.stack(tokens, dim=1)


def action_gain(past_metrics: dict[str, float], posterior_metrics: dict[str, float]) -> dict[str, Any]:
    error_fields = ("normalized_pose_error", "joint_angle_mae_deg", "velocity_error_per_s")
    correlation = "future_trajectory_correlation"; absolute, relative, better = {}, {}, {}
    for field in (*error_fields, correlation):
        gain = past_metrics[field] - posterior_metrics[field] if field in error_fields else posterior_metrics[field] - past_metrics[field]
        absolute[field] = float(gain); relative[field] = float(gain / max(abs(float(past_metrics[field])), 1e-8) * 100.0); better[field] = bool(gain > 0)
    return {"absolute_gain": absolute, "relative_gain_percent": relative, "posterior_better_by_metric": better, "better_metric_count": int(sum(better.values()))}


def deterministic_percentile_cases(scores: Iterable[float], starts: Iterable[int]) -> list[dict[str, Any]]:
    scores_array = np.asarray(list(scores), dtype=np.float64); starts_array = np.asarray(list(starts), dtype=np.int64)
    selected: list[dict[str, Any]] = []; used: set[int] = set()
    for label, percentile in (("low", 20), ("medium", 50), ("high", 80)):
        target = float(np.percentile(scores_array, percentile)); order = np.lexsort((starts_array, np.abs(scores_array - target)))
        index = next(int(value) for value in order if int(value) not in used); used.add(index)
        selected.append({"label": label, "percentile": percentile, "index": index, "start": int(starts_array[index]), "score": float(scores_array[index]), "target": target})
    return selected
