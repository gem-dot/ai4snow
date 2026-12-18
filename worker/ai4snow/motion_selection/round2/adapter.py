"""Round1 manifest and Foundation PoseSequence adapters for Round2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TemporalRange:
    start_state_frame: int
    stop_state_frame: int
    start_sec: float
    end_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def overlap_state_frames(left: TemporalRange, right: TemporalRange) -> int:
    return max(0, min(left.stop_state_frame, right.stop_state_frame) - max(left.start_state_frame, right.start_state_frame))


def temporally_separated(candidate: TemporalRange, selected: list[TemporalRange], minimum: int) -> bool:
    return all(abs(candidate.start_state_frame - item.start_state_frame) >= minimum for item in selected)


def _candidate_range(candidate: dict[str, Any]) -> TemporalRange:
    return TemporalRange(
        start_state_frame=int(candidate["start"]),
        stop_state_frame=int(candidate["stop"]),
        start_sec=float(candidate["start_sec"]),
        end_sec=float(candidate["end_sec"]),
    )


def selected_ranges(round1_manifest: dict[str, Any]) -> list[TemporalRange]:
    return [
        TemporalRange(
            start_state_frame=int(segment["state_frame_start"]),
            stop_state_frame=int(segment["state_frame_end_exclusive"]),
            start_sec=float(segment["start_sec"]),
            end_sec=float(segment["end_sec"]),
        )
        for segment in round1_manifest["segments"]
    ]


def deterministic_random_ranges(round1_manifest: dict[str, Any]) -> tuple[list[TemporalRange], dict[str, Any]]:
    config = round1_manifest["config"]
    count = int(config["segment_count"])
    minimum = int(config["min_start_separation_frames"])
    frozen_selected = selected_ranges(round1_manifest)
    pool = [_candidate_range(item) for item in round1_manifest["all_candidates"] if item["quality_gate_pass"]]
    nonoverlap = [candidate for candidate in pool if all(overlap_state_frames(candidate, item) == 0 for item in frozen_selected)]
    stable_offset = int(hashlib.sha256(round1_manifest["video_id"].encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(int(config["random_seed"]) + stable_offset)

    def sample(source: list[TemporalRange], attempts: int) -> list[TemporalRange]:
        for _ in range(attempts):
            chosen: list[TemporalRange] = []
            for index in rng.permutation(len(source)):
                candidate = source[int(index)]
                if temporally_separated(candidate, chosen, minimum):
                    chosen.append(candidate)
                if len(chosen) == count:
                    return sorted(chosen, key=lambda item: item.start_state_frame)
        return []

    chosen = sample(nonoverlap, 512)
    policy = "strict_zero_overlap"
    if not chosen:
        policy = "minimum_overlap_fallback"
        best: list[TemporalRange] = []
        best_overlap = float("inf")
        for _ in range(2048):
            candidate_set: list[TemporalRange] = []
            for index in rng.permutation(len(pool)):
                candidate = pool[int(index)]
                if temporally_separated(candidate, candidate_set, minimum):
                    candidate_set.append(candidate)
                if len(candidate_set) == count:
                    total_overlap = sum(overlap_state_frames(candidate, item) for candidate in candidate_set for item in frozen_selected)
                    if total_overlap < best_overlap:
                        best = sorted(candidate_set, key=lambda item: item.start_state_frame)
                        best_overlap = total_overlap
                    break
        chosen = best
    if len(chosen) != count:
        raise RuntimeError(f"could not construct complete deterministic Random group for {round1_manifest['video_id']}")
    overlap = int(sum(overlap_state_frames(candidate, item) for candidate in chosen for item in frozen_selected))
    return chosen, {
        "seed": int(config["random_seed"]),
        "policy": policy,
        "quality_gated_pool_count": len(pool),
        "zero_overlap_pool_count": len(nonoverlap),
        "selected_overlap_state_frames": overlap,
        "minimum_start_separation_state_frames": minimum,
    }


def load_pose_sequence(path: Path) -> dict[str, Any]:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"PoseSequence is not a dictionary: {path}")
    required = {"keypoints", "timestamp", "source_frame_index"}
    if required - set(payload):
        raise ValueError(f"PoseSequence missing fields: {required - set(payload)}")
    keypoints = np.asarray(payload["keypoints"], dtype=np.float32)
    timestamps = np.asarray(payload["timestamp"], dtype=np.float64)
    source_frames = np.asarray(payload["source_frame_index"], dtype=np.int64)
    if keypoints.shape != (len(timestamps), 17, 3) or len(source_frames) != len(timestamps):
        raise ValueError(f"invalid PoseSequence shapes in {path}")
    if not np.isfinite(keypoints).all() or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError(f"PoseSequence contains invalid numeric data: {path}")
    return {"keypoints": keypoints, "timestamps": timestamps, "source_frame_index": source_frames}


def slice_pose_sequence(pose: dict[str, Any], temporal_range: TemporalRange) -> dict[str, np.ndarray]:
    timestamps = pose["timestamps"]
    mask = (timestamps >= temporal_range.start_sec - 1e-9) & (timestamps < temporal_range.end_sec - 1e-9)
    indices = np.flatnonzero(mask)
    if len(indices) < 5:
        raise ValueError(f"range {temporal_range.start_sec:.3f}-{temporal_range.end_sec:.3f}s has only {len(indices)} PoseSequence frames")
    return {
        "keypoints": pose["keypoints"][indices],
        "timestamps": timestamps[indices],
        "source_frame_index": pose["source_frame_index"][indices],
    }
