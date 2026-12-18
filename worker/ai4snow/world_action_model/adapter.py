"""Foundation PoseSequence + selected ranges -> HumanMotionSequence-v1.

The adapter is the only integration layer that knows the saved Foundation
PoseSequence location/shape.  It reuses SkiState-v0 and never invokes human
detection, tracking, or pose estimation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from .state_builder import FEATURE_NAMES, FEATURE_SLICES, SourceSpec, build_video_state


SCHEMA = "HumanMotionSequence-v1"


@dataclass(frozen=True)
class SelectedRange:
    segment_id: int
    state_frame_start: int
    state_frame_end_exclusive: int
    start_sec: float
    end_sec: float
    score: float | None = None
    quality_score: float | None = None

    @property
    def frames(self) -> int:
        return self.state_frame_end_exclusive - self.state_frame_start

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "state_frame_start": self.state_frame_start,
            "state_frame_end_exclusive": self.state_frame_end_exclusive,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "frames": self.frames,
            "score": self.score,
            "quality_score": self.quality_score,
        }


@dataclass(frozen=True)
class HumanMotionSequence:
    fps: float
    timestamps: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    valid_mask: np.ndarray
    action_valid_mask: np.ndarray
    segment_ids: np.ndarray
    source_frame_indices: np.ndarray
    quality_mask: np.ndarray
    body_scale_px: np.ndarray
    selected_ranges: tuple[SelectedRange, ...]
    metadata: dict[str, Any]

    def validate(self) -> None:
        frames, state_dim = self.states.shape
        expected = {
            "timestamps": (frames,),
            "valid_mask": (frames,),
            "segment_ids": (frames,),
            "source_frame_indices": (frames,),
            "quality_mask": (frames,),
            "body_scale_px": (frames,),
            "actions": (max(frames - 1, 0), state_dim),
            "action_valid_mask": (max(frames - 1, 0),),
        }
        for name, shape in expected.items():
            if np.asarray(getattr(self, name)).shape != shape:
                raise ValueError(f"{name} shape mismatch: {np.asarray(getattr(self, name)).shape} != {shape}")
        if frames == 0 or not self.selected_ranges:
            raise ValueError("HumanMotionSequence must contain at least one selected range")
        if not np.isfinite(self.states).all() or not np.isfinite(self.actions).all():
            raise ValueError("HumanMotionSequence contains NaN/Inf")
        if not np.isfinite(self.timestamps).all() or np.any(np.diff(self.timestamps) <= 0):
            raise ValueError("timestamps must retain strictly increasing global time")
        same_segment = self.segment_ids[1:] == self.segment_ids[:-1]
        expected_action_valid = same_segment & self.valid_mask[1:] & self.valid_mask[:-1]
        if not np.array_equal(self.action_valid_mask, expected_action_valid):
            raise ValueError("action_valid_mask does not match state validity and segment boundaries")
        if np.any(self.actions[~same_segment] != 0):
            raise ValueError("cross-segment action deltas must be zero")

    @property
    def state_dim(self) -> int:
        return int(self.states.shape[1])

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[1])

    def to_torch_payload(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema": SCHEMA,
            "fps": self.fps,
            "timestamps": torch.from_numpy(self.timestamps.copy()),
            "states": torch.from_numpy(self.states.copy()),
            "actions": torch.from_numpy(self.actions.copy()),
            "valid_mask": torch.from_numpy(self.valid_mask.copy()),
            "action_valid_mask": torch.from_numpy(self.action_valid_mask.copy()),
            "segment_ids": torch.from_numpy(self.segment_ids.copy()),
            "source_frame_indices": torch.from_numpy(self.source_frame_indices.copy()),
            "quality_mask": torch.from_numpy(self.quality_mask.copy()),
            "body_scale_px": torch.from_numpy(self.body_scale_px.copy()),
            "selected_ranges": [item.to_dict() for item in self.selected_ranges],
            "metadata": self.metadata,
        }


def _coerce_range(value: Any, index: int) -> SelectedRange:
    if hasattr(value, "start") and hasattr(value, "stop"):
        return SelectedRange(
            segment_id=index,
            state_frame_start=int(value.start),
            state_frame_end_exclusive=int(value.stop),
            start_sec=float(value.start_sec),
            end_sec=float(value.end_sec),
            score=float(value.motion_value_score),
            quality_score=float(value.quality_score),
        )
    if isinstance(value, dict):
        start = value.get("state_frame_start", value.get("start"))
        stop = value.get("state_frame_end_exclusive", value.get("stop"))
        if start is None or stop is None:
            raise ValueError(f"selected range {index} has no state frame bounds")
        return SelectedRange(
            segment_id=int(value.get("segment_id", value.get("segment", index))),
            state_frame_start=int(start),
            state_frame_end_exclusive=int(stop),
            start_sec=float(value["start_sec"]),
            end_sec=float(value["end_sec"]),
            score=None if value.get("score") is None else float(value["score"]),
            quality_score=None if value.get("quality_score") is None else float(value["quality_score"]),
        )
    raise TypeError(f"unsupported selected range type: {type(value)!r}")


def _nearest_indices(source_t: np.ndarray, target_t: np.ndarray) -> np.ndarray:
    right = np.searchsorted(source_t, target_t, side="left")
    right = np.clip(right, 0, len(source_t) - 1)
    left = np.clip(right - 1, 0, len(source_t) - 1)
    choose_left = np.abs(target_t - source_t[left]) <= np.abs(source_t[right] - target_t)
    return np.where(choose_left, left, right)


def build_human_motion_sequence(
    source: SourceSpec,
    selected_ranges: Iterable[Any],
    *,
    target_fps: float = 30.0,
) -> HumanMotionSequence:
    """Build selected HumanMotionSequence from saved Foundation output only."""
    ranges = tuple(_coerce_range(value, index) for index, value in enumerate(selected_ranges))
    if not ranges:
        raise ValueError("selected_ranges is empty")
    for previous, current in zip(ranges[:-1], ranges[1:]):
        if current.state_frame_start < previous.state_frame_end_exclusive:
            raise ValueError("selected ranges must be chronological and non-overlapping")

    full = build_video_state(source, target_fps=target_fps)
    full_states = np.asarray(full["state"], dtype=np.float32)
    full_timestamps = np.asarray(full["timestamps"], dtype=np.float64)
    full_quality = np.asarray(full["quality_mask"], dtype=np.int8)
    full_scale = np.asarray(full["body_scale_px"], dtype=np.float32)
    pose = torch.load(source.pose_path, map_location="cpu", weights_only=False)
    pose_timestamps = np.asarray(pose["timestamp"], dtype=np.float64)
    pose_source_frames = np.asarray(pose["source_frame_index"], dtype=np.int64)
    full_source_frames = pose_source_frames[_nearest_indices(pose_timestamps, full_timestamps)]

    state_rows: list[np.ndarray] = []
    timestamp_rows: list[np.ndarray] = []
    quality_rows: list[np.ndarray] = []
    scale_rows: list[np.ndarray] = []
    source_frame_rows: list[np.ndarray] = []
    segment_rows: list[np.ndarray] = []
    for selected in ranges:
        start, stop = selected.state_frame_start, selected.state_frame_end_exclusive
        if start < 0 or stop > len(full_states) or stop <= start:
            raise ValueError(f"selected range outside SkiState-v0: {start}:{stop} of {len(full_states)}")
        expected_start = full_timestamps[start]
        expected_end = full_timestamps[start] + (stop - start) / target_fps
        if abs(selected.start_sec - expected_start) > 1e-5 or abs(selected.end_sec - expected_end) > 1e-5:
            raise ValueError(
                f"selected range time/frame mismatch for segment {selected.segment_id}: "
                f"declared {selected.start_sec:.6f}-{selected.end_sec:.6f}, "
                f"state {expected_start:.6f}-{expected_end:.6f}"
            )
        selection = slice(start, stop)
        state_rows.append(full_states[selection])
        timestamp_rows.append(full_timestamps[selection])
        quality_rows.append(full_quality[selection])
        scale_rows.append(full_scale[selection])
        source_frame_rows.append(full_source_frames[selection])
        segment_rows.append(np.full(stop - start, selected.segment_id, dtype=np.int64))

    states = np.concatenate(state_rows).astype(np.float32, copy=False)
    timestamps = np.concatenate(timestamp_rows).astype(np.float64, copy=False)
    quality = np.concatenate(quality_rows).astype(np.int8, copy=False)
    body_scale = np.concatenate(scale_rows).astype(np.float32, copy=False)
    source_frames = np.concatenate(source_frame_rows).astype(np.int64, copy=False)
    segment_ids = np.concatenate(segment_rows)
    valid = quality > 0
    same_segment = segment_ids[1:] == segment_ids[:-1]
    actions = np.diff(states, axis=0).astype(np.float32)
    actions[~same_segment] = 0.0
    action_valid = same_segment & valid[1:] & valid[:-1]
    boundary_transition_indices = np.flatnonzero(~same_segment).astype(int).tolist()

    result = HumanMotionSequence(
        fps=float(target_fps),
        timestamps=timestamps,
        states=states,
        actions=actions,
        valid_mask=valid.astype(bool),
        action_valid_mask=action_valid.astype(bool),
        segment_ids=segment_ids,
        source_frame_indices=source_frames,
        quality_mask=quality,
        body_scale_px=body_scale,
        selected_ranges=ranges,
        metadata={
            "video_id": source.video_id,
            "video_path": str(source.video_path.resolve()),
            "foundation_pose_sequence_path": str(source.pose_path.resolve()),
            "foundation_profile_path": str(source.profile_path.resolve()),
            "upstream_recomputed": False,
            "state_schema": "SkiState-v0",
            "state_feature_names": list(FEATURE_NAMES),
            "state_feature_slices": FEATURE_SLICES,
            "state_representation": (
                "131D pelvis-centered/body-scale-normalized COCO17 pose (34), joint confidence (17), "
                "normalized pose velocity (34), acceleration (34), and motion descriptors (12)"
            ),
            "action_representation": (
                "131D adjacent-frame state delta for auditability; cross-segment deltas are zero and invalid. "
                "The learned WAM action is separately represented by three discrete latent tokens."
            ),
            "boundary_transition_indices": boundary_transition_indices,
            "boundary_rule": "global timestamps and segment_ids are retained; no transition crosses a selected-window boundary",
            "full_state_frames": int(len(full_states)),
            "source_pose_frames": int(full["source_frame_count"]),
        },
    )
    result.validate()
    return result
