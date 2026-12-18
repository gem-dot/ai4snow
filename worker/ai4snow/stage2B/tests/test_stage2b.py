import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parents[1]
AI4SNOW_ROOT = HERE.parent
sys.path.insert(0, str(AI4SNOW_ROOT))
sys.path.insert(0, str(HERE))

from canonicalizer import canonicalize_pose
from pose3d_sequence import Pose3DSequence
from quality_metrics import bone_length_statistics, temporal_statistics
from renderer import render_pose3d_sequence
from temporal_blender import plan_windows


def make_sequence(frames=6):
    joints = np.zeros((frames, 17, 3), dtype=np.float32)
    joints[:, 1, 0] = 0.2
    joints[:, 4, 0] = -0.2
    joints[:, 2] = [0.2, -0.4, 0]
    joints[:, 5] = [-0.2, -0.4, 0]
    joints[:, 3] = [0.2, -0.8, 0]
    joints[:, 6] = [-0.2, -0.8, 0]
    joints[:, 7] = [0, 0.25, 0]
    joints[:, 8] = [0, 0.5, 0]
    joints[:, 9] = [0, 0.65, 0]
    joints[:, 10] = [0, 0.75, 0]
    joints[:, 11] = [-0.3, 0.5, 0]
    joints[:, 14] = [0.3, 0.5, 0]
    joints[:, 12] = [-0.5, 0.35, 0]
    joints[:, 15] = [0.5, 0.35, 0]
    joints[:, 13] = [-0.65, 0.2, 0]
    joints[:, 16] = [0.65, 0.2, 0]
    return joints


class Stage2BTest(unittest.TestCase):
    def test_real_video_window_plan(self):
        clips = plan_windows(479)
        self.assertEqual([(item.start, item.stop) for item in clips], [(0, 243), (81, 324), (162, 405), (243, 479)])

    def test_canonicalizer_centers_and_scales(self):
        result = canonicalize_pose(make_sequence(), np.ones((6, 17), dtype=np.float32))
        np.testing.assert_allclose(result.joints_3d[:, 0], 0.0)
        self.assertGreater(result.body_scale, 0.0)
        self.assertEqual(result.joints_3d.shape, (6, 17, 3))

    def test_npz_round_trip_and_metrics(self):
        sequence = Pose3DSequence(
            timestamps=np.arange(6) / 30.0,
            source_frame_index=np.arange(6),
            joints_3d=make_sequence(),
            confidence=np.ones((6, 17), dtype=np.float32),
            root_joint=np.zeros((6, 3), dtype=np.float32),
            body_scale=1.0,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = sequence.save_npz(Path(directory) / "pose3d.npz")
            loaded = Pose3DSequence.load_npz(path)
            with np.load(path, allow_pickle=False) as payload:
                self.assertIn("timestamps", payload.files)
                self.assertIn("timestamp", payload.files)
        self.assertEqual(loaded.joints_3d.shape, (6, 17, 3))
        self.assertEqual(temporal_statistics(loaded)["mean_frame_jump"], 0.0)
        self.assertLess(bone_length_statistics(loaded)["mean_bone_cv"], 1e-6)

    def test_renderer_writes_decodable_video(self):
        sequence = Pose3DSequence(
            timestamps=np.arange(3) / 30.0,
            source_frame_index=np.arange(3),
            joints_3d=make_sequence(3),
            confidence=np.ones((3, 17), dtype=np.float32),
            root_joint=np.zeros((3, 3), dtype=np.float32),
            body_scale=1.0,
        )
        with tempfile.TemporaryDirectory() as directory:
            path, _, _ = render_pose3d_sequence(
                sequence, Path(directory) / "test.mp4", width=320, height=320
            )
            self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
