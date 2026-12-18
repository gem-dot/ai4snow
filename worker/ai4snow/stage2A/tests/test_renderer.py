from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


STAGE2A_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE2A_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE2A_ROOT))

from renderer import render_skeleton_video  # noqa: E402
from test_canonicalizer import rigid_h36m_sequence  # noqa: E402


class RendererTests(unittest.TestCase):
    def test_real_mesh_video_has_all_frames(self) -> None:
        joints = rigid_h36m_sequence(frames=3)
        timestamps = np.arange(3, dtype=np.float64) / 30.0
        with tempfile.TemporaryDirectory(prefix="stage2a-render-") as directory:
            path = Path(directory) / "smoke.mp4"
            render_skeleton_video(joints, timestamps, path, fps=30.0, size=128)
            capture = cv2.VideoCapture(str(path))
            self.assertTrue(capture.isOpened())
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
            ok, frame = capture.read()
            capture.release()
            self.assertTrue(ok)
            self.assertEqual(frame.shape[:2], (128, 128))
            self.assertGreater(float(frame.std()), 1.0)


if __name__ == "__main__":
    unittest.main()
