"""Thin reuse layer around the Stage1 audited sliding-window implementation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from experiments.motionbert_lite.adapter import (
    infer_sliding_windows,
    sliding_window_slices,
)


WINDOW = 243
STRIDE = 81
OVERLAP = WINDOW - STRIDE


def plan_windows(frame_count: int) -> tuple[slice, ...]:
    return sliding_window_slices(frame_count, window=WINDOW, stride=STRIDE)


def blend_precomputed_windows(
    normalized_h36m17: np.ndarray,
    predictions: Sequence[np.ndarray],
) -> tuple[np.ndarray, tuple[slice, ...]]:
    """Reuse the audited depth alignment and raised-cosine overlap-add code."""

    expected_clips = plan_windows(len(normalized_h36m17))
    if len(predictions) != len(expected_clips):
        raise ValueError(
            f"received {len(predictions)} predictions for {len(expected_clips)} windows"
        )
    iterator = iter(predictions)

    def precomputed_infer(_: np.ndarray) -> np.ndarray:
        return next(iterator)

    blended, clips = infer_sliding_windows(
        normalized_h36m17,
        precomputed_infer,
        window=WINDOW,
        stride=STRIDE,
        align_depth=True,
    )
    return blended, clips

