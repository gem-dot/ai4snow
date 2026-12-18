"""Deterministic diversity-aware segment selection and random baseline."""

from __future__ import annotations

import hashlib
from itertools import combinations
from typing import Any

import numpy as np

from .features import CandidateWindow, SelectionConfig


def descriptor_distance(left: CandidateWindow, right: CandidateWindow) -> float:
    distance = float(np.linalg.norm(left.descriptor - right.descriptor) / np.sqrt(len(left.descriptor)))
    return float(1.0 - np.exp(-distance))


def temporally_separated(candidate: CandidateWindow, selected: list[CandidateWindow], minimum: int) -> bool:
    return all(abs(candidate.start - item.start) >= minimum for item in selected)


def select_segments(candidates: list[CandidateWindow], config: SelectionConfig) -> list[CandidateWindow]:
    pool = [candidate for candidate in candidates if candidate.quality_gate_pass]
    selected: list[CandidateWindow] = []
    while pool and len(selected) < config.segment_count:
        eligible = [candidate for candidate in pool if temporally_separated(candidate, selected, config.min_start_separation_frames)]
        if not eligible:
            break
        ranked = []
        for candidate in eligible:
            diversity = 1.0 if not selected else min(descriptor_distance(candidate, item) for item in selected)
            score = (1.0 - config.diversity_weight) * candidate.motion_value_score + config.diversity_weight * diversity
            ranked.append((score, candidate.motion_value_score, -candidate.start, diversity, candidate))
        _, _, _, diversity, winner = max(ranked, key=lambda item: item[:3])
        winner.selection_rank = len(selected) + 1
        winner.diversity_score = float(diversity)
        winner.selection_score = float((1.0 - config.diversity_weight) * winner.motion_value_score + config.diversity_weight * diversity)
        selected.append(winner)
        pool.remove(winner)
    return sorted(selected, key=lambda candidate: candidate.start)


def deterministic_random_baseline(
    candidates: list[CandidateWindow],
    config: SelectionConfig,
    video_id: str,
) -> list[CandidateWindow]:
    pool = [candidate for candidate in candidates if candidate.quality_gate_pass]
    stable_offset = int(hashlib.sha256(video_id.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(config.random_seed + stable_offset)
    for _ in range(128):
        order = rng.permutation(len(pool))
        selected: list[CandidateWindow] = []
        for index in order:
            candidate = pool[int(index)]
            if temporally_separated(candidate, selected, config.min_start_separation_frames):
                selected.append(candidate)
            if len(selected) == config.segment_count:
                return sorted(selected, key=lambda item: item.start)
    return []


def set_diversity(windows: list[CandidateWindow]) -> float:
    if len(windows) < 2:
        return 0.0
    return float(np.mean([descriptor_distance(left, right) for left, right in combinations(windows, 2)]))


def summarize_set(windows: list[CandidateWindow], config: SelectionConfig) -> dict[str, Any]:
    if not windows:
        return {
            "segment_count": 0,
            "duration_s": 0.0,
            "quality_score": None,
            "motion_information_density": None,
            "diversity": None,
            "mean_motion_value_score": None,
            "normalized_components": {},
            "raw_components": {},
        }
    normalized_components = {
        field: float(np.mean([window.normalized[field] for window in windows]))
        for field in config.component_weights
    }
    raw_components = {
        field: float(np.mean([window.raw[field] for window in windows]))
        for field in config.component_weights
    }
    information_fields = ("motion_magnitude", "joint_change", "torso_change", "vertical_root_change", "action_information")
    information_density = float(np.mean([normalized_components[field] for field in information_fields]))
    return {
        "segment_count": len(windows),
        "duration_s": float(len(windows) * config.window_frames / config.target_fps),
        "quality_score": float(np.mean([window.quality_score for window in windows])),
        "motion_information_density": information_density,
        "diversity": set_diversity(windows),
        "mean_motion_value_score": float(np.mean([window.motion_value_score for window in windows])),
        "normalized_components": normalized_components,
        "raw_components": raw_components,
    }


def compare_selected_random(selected: dict[str, Any], random: dict[str, Any]) -> dict[str, Any]:
    if not selected["segment_count"] or not random["segment_count"]:
        return {"available": False, "reason": "one set has no complete three-segment selection"}
    fields = ("motion_magnitude", "joint_change", "torso_change", "vertical_root_change", "action_information")
    component_gain = {
        field: float(selected["normalized_components"][field] - random["normalized_components"][field])
        for field in fields
    }
    density_gain = float(selected["motion_information_density"] - random["motion_information_density"])
    relative = float(density_gain / max(abs(random["motion_information_density"]), 1e-8) * 100.0)
    return {
        "available": True,
        "motion_information_density_absolute_gain": density_gain,
        "motion_information_density_relative_gain_percent": relative,
        "quality_score_gain": float(selected["quality_score"] - random["quality_score"]),
        "diversity_gain": float(selected["diversity"] - random["diversity"]),
        "normalized_component_gain": component_gain,
        "selected_better_component_count": int(sum(value > 0 for value in component_gain.values())),
        "selected_better_information_density": bool(density_gain > 0),
    }


def why_selected(window: CandidateWindow, config: SelectionConfig) -> str:
    labels = {
        "motion_magnitude": "robust motion magnitude",
        "joint_change": "knee/hip change",
        "torso_change": "torso/axis transition",
        "vertical_root_change": "vertical/root change",
        "action_information": "changing latent-action evidence",
        "temporal_stability": "temporal stability",
    }
    ranked = sorted(config.component_weights, key=lambda field: window.normalized.get(field, 0.0), reverse=True)
    top = [labels[field] for field in ranked[:2]]
    if window.selection_rank and window.selection_rank > 1 and (window.diversity_score or 0.0) >= 0.5:
        top.append("different motion descriptor from earlier selections")
    return "High usable pose quality + " + " + ".join(top)
