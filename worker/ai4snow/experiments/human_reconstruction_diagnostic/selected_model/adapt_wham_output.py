#!/usr/bin/env python3
"""Convert an official WHAM pkl to a lossless StrongPose3DSequence archive.

No joint array is invented: `joints_3d` is present only when the caller gives a
compatible SMPL joint regressor and the official output contains vertices.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import joblib
import numpy as np

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pkl", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--smpl-j-regressor", type=Path)
    args = ap.parse_args()
    raw = joblib.load(args.pkl)
    if not isinstance(raw, dict) or not raw:
        raise ValueError("WHAM pkl does not contain track results")
    track_id = sorted(raw)[0]
    item = raw[track_id]
    required = ["frame_ids", "pose", "trans", "pose_world", "trans_world", "betas", "verts"]
    missing = [k for k in required if k not in item]
    if missing:
        raise ValueError(f"missing official WHAM fields: {missing}")
    frame_ids = np.asarray(item["frame_ids"], dtype=np.int64)
    verts = np.asarray(item["verts"], dtype=np.float32)
    joints = None
    if args.smpl_j_regressor:
        reg = np.asarray(joblib.load(args.smpl_j_regressor) if args.smpl_j_regressor.suffix in {".pkl", ".joblib"} else np.load(args.smpl_j_regressor), dtype=np.float32)
        if reg.ndim != 2 or reg.shape[1] != verts.shape[1]:
            raise ValueError(f"joint regressor shape {reg.shape} incompatible with verts {verts.shape}")
        joints = np.einsum("jv,tvc->tjc", reg, verts)
    timestamps = frame_ids.astype(np.float64) / float(args.fps)
    payload = {
        "schema": np.asarray("StrongPose3DSequence-v1"),
        "model_source": np.asarray("WHAM-official"),
        "timestamps": timestamps,
        "source_frame_index": frame_ids,
        "root_position": np.asarray(item["trans_world"], dtype=np.float32),
        "root_orientation": np.asarray(item["pose_world"], dtype=np.float32)[:, :3],
        "pose_parameters": np.asarray(item["pose"], dtype=np.float32),
        "shape": np.asarray(item["betas"], dtype=np.float32),
        "vertices": verts,
    }
    if joints is not None:
        payload["joints_3d"] = joints.astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    args.output.with_suffix(".json").write_text(json.dumps({
        "schema": "StrongPose3DSequence-v1", "model_source": "WHAM-official",
        "track_id": str(track_id), "frames": int(len(frame_ids)),
        "fps": float(args.fps), "joints_available": joints is not None,
        "official_input_fields_preserved": required,
    }, indent=2) + "\n", encoding="utf-8")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
