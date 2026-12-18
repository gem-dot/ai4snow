from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

AI4SNOW_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AI4SNOW_ROOT))

from world_action_model.adapter import HumanMotionSequence, SelectedRange
from world_action_model.reconstruction_v1 import (
    FrozenReconstructor,
    assemble_reconstructed_segments,
    prepare_reconstruction_windows,
    reconstruct_blocks,
    reconstruction_metrics,
)


def _sequence_and_full_state() -> tuple[HumanMotionSequence, np.ndarray, np.ndarray]:
    full = np.arange(180 * 131, dtype=np.float32).reshape(180, 131) / 1000.0
    quality = np.full(180, 2, dtype=np.int8)
    ranges = (
        SelectedRange(0, 50, 80, 50 / 30, 80 / 30),
        SelectedRange(1, 100, 130, 100 / 30, 130 / 30),
        SelectedRange(2, 140, 170, 140 / 30, 170 / 30),
    )
    states = np.concatenate([full[item.state_frame_start:item.state_frame_end_exclusive] for item in ranges])
    timestamps = np.concatenate([
        np.arange(item.state_frame_start, item.state_frame_end_exclusive, dtype=np.float64) / 30.0
        for item in ranges
    ])
    segment_ids = np.repeat(np.arange(3, dtype=np.int64), 30)
    same_segment = segment_ids[1:] == segment_ids[:-1]
    actions = np.diff(states, axis=0).astype(np.float32)
    actions[~same_segment] = 0
    sequence = HumanMotionSequence(
        fps=30.0,
        timestamps=timestamps,
        states=states,
        actions=actions,
        valid_mask=np.ones(90, dtype=bool),
        action_valid_mask=same_segment,
        segment_ids=segment_ids,
        source_frame_indices=np.concatenate([
            np.arange(item.state_frame_start, item.state_frame_end_exclusive, dtype=np.int64)
            for item in ranges
        ]),
        quality_mask=np.full(90, 2, dtype=np.int8),
        body_scale_px=np.ones(90, dtype=np.float32),
        selected_ranges=ranges,
        metadata={"boundary_transition_indices": [29, 59]},
    )
    sequence.validate()
    return sequence, full, quality


def test_windows_target_exact_selected_frames_and_never_cross_segments() -> None:
    sequence, full, quality = _sequence_and_full_state()
    windows = prepare_reconstruction_windows(sequence, full, quality)
    assert windows.past.shape == (6, 30, 131)
    assert windows.target.shape == (6, 15, 131)
    assert windows.context_frame_starts.tolist() == [20, 35, 70, 85, 110, 125]
    assert windows.target_frame_indices[:, 0].tolist() == [50, 65, 100, 115, 140, 155]
    assert windows.target_frame_indices[:, -1].tolist() == [64, 79, 114, 129, 154, 169]
    np.testing.assert_array_equal(windows.target.reshape(90, 131), sequence.states)


def test_block_assembly_preserves_segment_order() -> None:
    blocks = np.stack([np.full((15, 131), index, dtype=np.float32) for index in range(6)])
    segment_ids = np.asarray([0, 0, 1, 1, 2, 2])
    block_ids = np.asarray([0, 1, 0, 1, 0, 1])
    result = assemble_reconstructed_segments(blocks, segment_ids, block_ids)
    assert result.shape == (3, 30, 131)
    assert result[0, 14, 0] == 0 and result[0, 15, 0] == 1
    assert result[1, 0, 0] == 2 and result[2, -1, 0] == 5


class _Encoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.target_seen: torch.Tensor | None = None

    def forward(self, past: torch.Tensor, target: torch.Tensor):
        self.target_seen = target.clone()
        batch = len(past)
        return (
            torch.zeros(batch, 3, 16, device=past.device),
            torch.zeros(batch, 64, device=past.device),
            torch.zeros(batch, 3, 46, device=past.device),
        )


class _Quantizer(torch.nn.Module):
    def forward(self, latent: torch.Tensor):
        return {
            "quantized": latent,
            "indices": torch.zeros(len(latent), dtype=torch.long, device=latent.device),
            "distances": torch.zeros(len(latent), 16, device=latent.device),
        }


class _Decoder(torch.nn.Module):
    def forward(self, past_summary: torch.Tensor, quantized: torch.Tensor):
        return torch.zeros(len(past_summary), 15, 131, device=past_summary.device)


def test_posterior_reconstruction_shape_finite_and_metrics() -> None:
    sequence, full, quality = _sequence_and_full_state()
    windows = prepare_reconstruction_windows(sequence, full, quality)
    encoder = _Encoder()
    models = FrozenReconstructor(
        device=torch.device("cpu"),
        encoder=encoder,
        quantizer=_Quantizer(),
        decoder=_Decoder(),
        mean=np.zeros(131, dtype=np.float32),
        std=np.ones(131, dtype=np.float32),
        checkpoint_path=Path("checkpoint.pt"),
        checkpoint_sha256="test",
        train_videos=(),
        validation_videos=(),
    )
    result = reconstruct_blocks(windows, models)
    assert result["reconstructed_blocks"].shape == (6, 15, 131)
    assert result["posterior_tokens"].shape == (6, 3)
    assert encoder.target_seen is not None
    np.testing.assert_allclose(encoder.target_seen.numpy(), windows.target, rtol=0, atol=0)
    segments = assemble_reconstructed_segments(result["reconstructed_blocks"], windows.segment_ids, windows.block_ids)
    ground_truth = sequence.states.reshape(3, 30, 131)
    metrics = reconstruction_metrics(segments, ground_truth, np.ones((3, 30), dtype=bool))
    assert np.isfinite(segments).all()
    assert metrics["state_mse"] > 0
    assert not metrics["reconstruction_temporal_sanity"]["cross_segment_transitions_included"]
