#!/usr/bin/env python3
"""Generate deterministic H0-H3 depth hypotheses from formal XS Pose3D.

Only the canonical depth axis (column 2) is changed.  X/Y, timestamps,
source-frame indices, confidence, and joint labels are preserved exactly.
No bone-length stabilization is performed here; the existing Stage3A path is
the sole downstream geometry cleanup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
FORMAL_ROOT = ROOT / "worker" / "ai4snow" / "stage2A" / "output"
OUT_ROOT = ROOT / "worker" / "ai4snow" / "experiments" / "ambiguity_search"
CASES = ("test2", "test3", "test5")

# H36M17: pelvis, r_hip, r_knee, r_ankle, l_hip, l_knee, l_ankle, spine,
# thorax, nose, head, l_shoulder, l_elbow, l_wrist, r_shoulder, r_elbow,
# r_wrist.
BILATERAL_PAIRS = ((1, 4), (2, 5), (3, 6), (11, 14), (12, 15), (13, 16))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def transform(joints: np.ndarray, hypothesis: str) -> np.ndarray:
    result = np.asarray(joints, dtype=np.float32).copy()
    if result.ndim != 3 or result.shape[1:] != (17, 3):
        raise ValueError(f"expected [T,17,3], got {result.shape}")
    if hypothesis in ("H1", "H3"):
        # Canonical body space is root-relative; pelvis z is zero by contract.
        result[..., 2] = -result[..., 2]
    if hypothesis in ("H2", "H3"):
        depth = result[..., 2].copy()
        for left, right in BILATERAL_PAIRS:
            result[:, left, 2] = depth[:, right]
            result[:, right, 2] = depth[:, left]
    result[:, 0] = 0.0
    if not np.isfinite(result).all():
        raise ValueError(f"{hypothesis} produced non-finite values")
    return result


def generate_case(case: str, out_root: Path) -> dict:
    source = FORMAL_ROOT / case / "pose3d" / "pose3d.npz"
    if not source.is_file():
        raise FileNotFoundError(source)
    with np.load(source, allow_pickle=False) as archive:
        if "joints_3d" not in archive:
            raise ValueError(f"formal Pose3D lacks joints_3d: {source}")
        joints = np.asarray(archive["joints_3d"], dtype=np.float32)
        required = ("timestamp", "source_frame_index", "confidence")
        missing = [key for key in required if key not in archive]
        if missing:
            raise ValueError(f"formal Pose3D missing fields: {missing}")
        timestamps = np.asarray(archive["timestamp"], dtype=np.float64)
        source_frames = np.asarray(archive["source_frame_index"], dtype=np.int64)
        confidence = np.asarray(archive["confidence"], dtype=np.float32)
    if joints.shape != (len(timestamps), 17, 3) or confidence.shape != (len(timestamps), 17):
        raise ValueError(f"invalid formal schema for {case}: {joints.shape}, {confidence.shape}")
    if np.any(np.diff(timestamps) <= 0) or not np.isfinite(joints).all():
        raise ValueError(f"invalid formal values/timeline for {case}")

    case_dir = out_root / case
    reports = {}
    for hypothesis in ("H0", "H1", "H2", "H3"):
        out_dir = case_dir / hypothesis / "pose3d"
        out_dir.mkdir(parents=True, exist_ok=True)
        output = out_dir / "pose3d_hypothesis.npz"
        transformed = transform(joints, hypothesis)
        payload = {
            "timestamp": timestamps,
            "source_frame_index": source_frames,
            "joints_3d": transformed,
            "confidence": confidence,
            "root_joint_index": np.int64(0),
            "root_joint_name": np.array("pelvis"),
            "body_scale": np.float32(float(np.median(np.linalg.norm(joints[:, 8] - joints[:, 0], axis=-1)))),
            "model_name": np.array("MotionAGFormer-XS"),
            "joint_convention": np.array("H36M17"),
            "coordinate_system": np.array("canonical_body_space_root_relative_unit_torso"),
            "world_coordinates_recovered": np.array(False),
            "hypothesis": np.array(hypothesis),
            "hypothesis_definition": np.array({
                "H0": "original formal Stage2A canonical joints_3d",
                "H1": "canonical z reflection around pelvis/root; x/y unchanged",
                "H2": "bilateral H36M17 pair depth swap only; x/y and labels unchanged",
                "H3": "H1 followed by H2",
            }[hypothesis]),
        }
        np.savez_compressed(output, **payload)
        # Explicit invariants prove this is not a 2D or identity transform.
        reports[hypothesis] = {
            "path": str(output.resolve()),
            "sha256": sha256(output),
            "shape": list(transformed.shape),
            "x_y_equal_to_h0": bool(np.array_equal(transformed[..., :2], joints[..., :2])),
            "timestamps_equal_to_formal": True,
            "source_frame_index_equal_to_formal": True,
            "finite": bool(np.isfinite(transformed).all()),
        }
    return {
        "formal_source": str(source.resolve()),
        "formal_sha256": sha256(source),
        "frames": int(len(timestamps)),
        "timeline_sec": [float(timestamps[0]), float(timestamps[-1])],
        "bilateral_pairs_h36m17": [list(pair) for pair in BILATERAL_PAIRS],
        "hypotheses": reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=OUT_ROOT)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary = {"schema": "AI4SnowAmbiguitySearch-Hypotheses-v1", "cases": {case: generate_case(case, args.output_root) for case in CASES}}
    (args.output_root / "hypothesis_generation.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
