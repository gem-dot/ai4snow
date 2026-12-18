"""Frozen-posterior and action-information utilities for Ski-WAM v2.1."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


@torch.no_grad()
def posterior_action_tokens(
    past: torch.Tensor,
    future: torch.Tensor,
    encoder: torch.nn.Module,
    quantizer: torch.nn.Module,
) -> torch.Tensor:
    """Future access ends at the frozen VQ bottleneck; return discrete IDs only."""
    latent, _, _ = encoder(past, future)
    batch, chunks, latent_dim = latent.shape
    quantized = quantizer(latent.reshape(batch * chunks, latent_dim))
    return quantized["indices"].reshape(batch, chunks)


def deterministic_shuffle(tokens: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle complete three-token sequences across validation samples."""
    tokens = np.asarray(tokens, dtype=np.int64)
    if tokens.ndim != 2 or tokens.shape[1] != 3:
        raise ValueError("posterior tokens must have shape [N,3]")
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(tokens))
    if len(tokens) > 1 and np.all(permutation == np.arange(len(tokens))):
        permutation = np.roll(permutation, 1)
    return tokens[permutation].copy(), permutation


def farthest_token_mapping(standardized_effects: np.ndarray) -> np.ndarray:
    """Map every token to its deterministic maximum-effect-distance alternative."""
    effects = np.asarray(standardized_effects, dtype=np.float64)
    if effects.ndim != 2 or len(effects) < 2:
        raise ValueError("effects must have shape [K,D], K>=2")
    distance = np.linalg.norm(effects[:, None, :] - effects[None, :, :], axis=-1)
    np.fill_diagonal(distance, -np.inf)
    return np.argmax(distance, axis=1).astype(np.int64)


def replace_with_wrong_action(tokens: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    tokens = np.asarray(tokens, dtype=np.int64)
    mapping = np.asarray(mapping, dtype=np.int64)
    wrong = mapping[tokens]
    if np.any(wrong == tokens):
        raise ValueError("wrong-action mapping must replace every token")
    return wrong


def prior_topk_metrics(logits: np.ndarray, posterior_tokens: np.ndarray) -> dict[str, Any]:
    logits = np.asarray(logits, dtype=np.float64)
    target = np.asarray(posterior_tokens, dtype=np.int64)
    if logits.shape[:-1] != target.shape:
        raise ValueError("logits/target shape mismatch")
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probability = np.exp(shifted); probability /= probability.sum(axis=-1, keepdims=True)
    order = np.argsort(-logits, axis=-1, kind="stable")
    rank = np.argmax(order == target[..., None], axis=-1) + 1
    chosen = np.take_along_axis(probability, target[..., None], axis=-1).squeeze(-1)
    entropy = -np.sum(probability * np.log(np.maximum(probability, 1e-12)), axis=-1)
    result: dict[str, Any] = {
        "top1_accuracy": float(np.mean(rank <= 1)),
        "top3_accuracy": float(np.mean(rank <= 3)),
        "top5_accuracy": float(np.mean(rank <= 5)),
        "nll": float(np.mean(-np.log(np.maximum(chosen, 1e-12)))),
        "mean_posterior_rank": float(np.mean(rank)),
        "mean_prior_entropy_nats": float(np.mean(entropy)),
        "normalized_prior_entropy": float(np.mean(entropy) / np.log(logits.shape[-1])),
        "top1_tokens": order[..., 0],
        "top3_tokens": order[..., :3],
        "top5_tokens": order[..., :5],
        "rank": rank,
    }
    return result


def deterministic_percentile_cases(scores: np.ndarray, starts: np.ndarray) -> list[dict[str, Any]]:
    scores = np.asarray(scores, dtype=np.float64); starts = np.asarray(starts, dtype=np.int64)
    selected: list[dict[str, Any]] = []; used: set[int] = set()
    for label, percentile in (("low", 20), ("medium", 50), ("high", 80)):
        target = float(np.percentile(scores, percentile))
        order = np.lexsort((starts, np.abs(scores - target)))
        index = next(int(value) for value in order if int(value) not in used); used.add(index)
        selected.append({"label": label, "percentile": percentile, "index": index, "start": int(starts[index]), "score": float(scores[index]), "target": target})
    return selected

