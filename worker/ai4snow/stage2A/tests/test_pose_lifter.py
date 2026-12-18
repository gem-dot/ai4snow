from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch


STAGE2A_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE2A_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE2A_ROOT))

from pose_lifter import (  # noqa: E402
    BOUNDARY_PAD,
    WINDOW_LENGTH,
    make_window_starts,
    sliding_window_inference,
)


class IdentityModel(torch.nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value


class PoseLifterTests(unittest.TestCase):
    def test_windows_cover_last_frame(self) -> None:
        padded_length = 479 + 2 * BOUNDARY_PAD
        starts = make_window_starts(padded_length, stride=9)
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1] + WINDOW_LENGTH, padded_length)

    def test_overlap_fusion_preserves_every_frame(self) -> None:
        rng = np.random.default_rng(7)
        model_input = rng.normal(size=(41, 17, 3)).astype(np.float32)
        output, window_count = sliding_window_inference(
            IdentityModel(),
            model_input,
            device=torch.device("cpu"),
            batch_size=3,
            stride=9,
            flip_augmentation=True,
        )
        expected = model_input - model_input[:, 0:1]
        np.testing.assert_allclose(output, expected, atol=2e-6)
        self.assertEqual(output.shape, (41, 17, 3))
        self.assertGreater(window_count, 1)


if __name__ == "__main__":
    unittest.main()
