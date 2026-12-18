from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

AI4SNOW_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AI4SNOW_ROOT))

from world_action_model.adapter import build_human_motion_sequence
from world_action_model.integration_v1 import FrozenWAM, run_deployable_wam
from world_action_model.state_builder import SourceSpec


def test_adapter_preserves_discontinuous_segment_boundaries() -> None:
    frames, state_dim = 12, 131
    state = np.arange(frames * state_dim, dtype=np.float32).reshape(frames, state_dim) / 100.0
    timestamps = np.arange(frames, dtype=np.float64) / 30.0
    built = {
        "state": state,
        "timestamps": timestamps,
        "quality_mask": np.full(frames, 2, dtype=np.int8),
        "body_scale_px": np.full(frames, 100.0, dtype=np.float32),
        "source_frame_count": frames,
    }
    pose = {
        "timestamp": timestamps,
        "source_frame_index": torch.arange(frames, dtype=torch.int64),
    }
    ranges = [
        {"segment": 0, "state_frame_start": 0, "state_frame_end_exclusive": 3, "start_sec": 0.0, "end_sec": 0.1},
        {"segment": 1, "state_frame_start": 6, "state_frame_end_exclusive": 9, "start_sec": 0.2, "end_sec": 0.3},
    ]
    source = SourceSpec("test", Path("video.mov"), Path("pose.pt"), Path("profile.json"))
    with patch("world_action_model.adapter.build_video_state", return_value=built), patch(
        "world_action_model.adapter.torch.load", return_value=pose
    ):
        sequence = build_human_motion_sequence(source, ranges)

    assert sequence.states.shape == (6, state_dim)
    assert sequence.actions.shape == (5, state_dim)
    assert sequence.segment_ids.tolist() == [0, 0, 0, 1, 1, 1]
    assert sequence.timestamps.tolist() == timestamps[[0, 1, 2, 6, 7, 8]].tolist()
    assert sequence.metadata["boundary_transition_indices"] == [2]
    assert not sequence.action_valid_mask[2]
    np.testing.assert_array_equal(sequence.actions[2], np.zeros(state_dim, dtype=np.float32))
    sequence.validate()


class _UniformPredictor(torch.nn.Module):
    def forward(self, past: torch.Tensor) -> torch.Tensor:
        return torch.zeros(len(past), 3, 16, device=past.device)


class _ActionDynamics(torch.nn.Module):
    def forward(self, past: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        value = tokens.float().mean(dim=1)[:, None, None]
        return value.expand(len(past), 15, past.shape[-1])


class _PastDynamics(torch.nn.Module):
    def forward(self, past: torch.Tensor) -> torch.Tensor:
        return torch.full((len(past), 15, past.shape[-1]), 7.0, device=past.device)


def test_uncertain_prior_falls_back_without_future_input() -> None:
    models = FrozenWAM(
        device=torch.device("cpu"),
        predictor=_UniformPredictor(),
        action_dynamics=_ActionDynamics(),
        past_dynamics=_PastDynamics(),
        mean=np.zeros(131, dtype=np.float32),
        std=np.ones(131, dtype=np.float32),
        checkpoint_paths={},
        checkpoint_sha256={},
        train_videos=(),
        validation_videos=(),
    )
    result = run_deployable_wam(np.zeros((2, 30, 131), dtype=np.float32), models)
    assert result["official"].shape == (2, 15, 131)
    assert result["top3_sequences"].shape == (2, 3, 3)
    assert not result["gate_decision"].any()
    np.testing.assert_allclose(result["official"], result["past_only"], rtol=0, atol=0)
