from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import torch

V1_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = V1_DIR.parent
sys.path[:0] = [str(V1_DIR), str(ROOT_DIR)]

from chunk_action import chunk_frame_mask, chunk_slices, expand_chunk_tokens, token_run_lengths
from models_v1 import ChunkActionPredictor


def test_chunk_indexing_is_six_six_three() -> None:
    assert chunk_slices() == ((0, 6), (6, 12), (12, 15))


def test_action_temporal_alignment() -> None:
    expanded = expand_chunk_tokens(np.asarray([[2, 5, 9]]))
    np.testing.assert_array_equal(expanded[0], [2] * 6 + [5] * 6 + [9] * 3)


def test_masked_final_chunk() -> None:
    mask = chunk_frame_mask().numpy()
    np.testing.assert_array_equal(mask.sum(axis=1), [6, 6, 3])
    np.testing.assert_array_equal(mask[2], [1, 1, 1, 0, 0, 0])


def test_inference_predictor_cannot_read_future() -> None:
    signature = inspect.signature(ChunkActionPredictor.forward)
    assert tuple(signature.parameters) == ("self", "past")
    model = ChunkActionPredictor(131).eval()
    past = torch.randn(2, 30, 131)
    with torch.no_grad():
        first = model(past)
        second = model(past.clone())
    torch.testing.assert_close(first, second)
    assert first.shape == (2, 3, 16)


def test_token_timeline_duration_calculation() -> None:
    stats = token_run_lengths(np.asarray([1] * 6 + [2] * 12))
    assert stats["runs"] == [6, 12]
    assert stats["frames"]["mean"] == 9.0
    assert abs(stats["seconds"]["mean"] - 0.3) < 1e-9
