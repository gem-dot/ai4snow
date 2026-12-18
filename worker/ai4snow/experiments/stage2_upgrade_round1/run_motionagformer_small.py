#!/usr/bin/env python3
"""Isolated Stage2 Round1: official MotionAGFormer-S (H36M, 81 frames).

This experiment reads the already-cached Foundation PoseSequence artifacts and
does not call Foundation/detection.  It reuses the audited COCO17->H36M17
adapter and normalization, then applies the official Small model with an
81-frame reflected-padding sliding window and the same flip TTA as XS.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import time
import types
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[4]
EXP_ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "experiments" / "human_modeling" / "motionagformer"
if str(AUDIT) not in sys.path:
    sys.path.insert(0, str(AUDIT))
if str(ROOT / "worker" / "ai4snow" / "stage2A") not in sys.path:
    sys.path.insert(0, str(ROOT / "worker" / "ai4snow" / "stage2A"))

from adapter import (  # noqa: E402
    DEFAULT_UPSTREAM_DIR,
    H36M_LEFT,
    H36M_RIGHT,
    _apply_portable_gcn_patch,
    _ensure_timm_drop_path_import,
    build_lifter_input,
    flip_h36m,
    resolve_device,
)
from canonicalizer import build_quality_metrics, canonicalize  # noqa: E402


WINDOW_LENGTH = 81
STRIDE = 27
PAD = WINDOW_LENGTH // 2
CHECKPOINT = EXP_ROOT / "weights" / "motionagformer-s-h36m.pth.tr"
CASES: dict[str, dict[str, Any]] = {
    "test2": {"start": 17.100, "end": 21.060, "video": ROOT / "worker" / "ai4snow" / "input" / "test2.MP4", "baseline_motion": ROOT / "worker" / "ai4snow" / "output" / "avatar_preview_validation" / "test2" / "stage5_round2" / "optimized_avatar_motion.npz"},
    "test3": {"start": 15.992, "end": 19.972, "video": ROOT / "worker" / "ai4snow" / "input" / "test3.mov", "baseline_motion": ROOT / "worker" / "ai4snow" / "ski_motion" / "output" / "generalization" / "case_B" / "round2" / "optimized_avatar_motion.npz"},
    "test5": {"start": 3.232, "end": 7.197, "video": ROOT / "worker" / "ai4snow" / "input" / "test5.mov", "baseline_motion": ROOT / "worker" / "ai4snow" / "ski_motion" / "output" / "generalization" / "case_C" / "round2" / "optimized_avatar_motion.npz"},
}


SMALL_CONFIG: dict[str, Any] = {
    "n_layers": 26, "dim_in": 3, "dim_feat": 64, "dim_rep": 512, "dim_out": 3,
    "mlp_ratio": 4, "act_layer": nn.GELU, "attn_drop": 0.0, "drop": 0.0,
    "drop_path": 0.0, "use_layer_scale": True, "layer_scale_init_value": 1e-5,
    "use_adaptive_fusion": True, "num_heads": 8, "qkv_bias": False, "qkv_scale": None,
    "hierarchical": False, "num_joints": 17, "use_temporal_similarity": True,
    "temporal_connection_len": 1, "use_tcn": False, "graph_only": False,
    "neighbour_num": 2, "n_frames": WINDOW_LENGTH,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_small(device: torch.device) -> nn.Module:
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"official MotionAGFormer-S H36M checkpoint missing: {CHECKPOINT}")
    _ensure_timm_drop_path_import()
    upstream = str(DEFAULT_UPSTREAM_DIR.resolve())
    if upstream not in sys.path:
        sys.path.insert(0, upstream)
    model_module = importlib.import_module("model.MotionAGFormer")
    graph_module = importlib.import_module("model.modules.graph")
    if device.type == "mps":
        _apply_portable_gcn_patch(graph_module.GCN)
    model = model_module.MotionAGFormer(**SMALL_CONFIG)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    clean = OrderedDict((key.removeprefix("module."), value) for key, value in state.items())
    model.load_state_dict(clean, strict=True)
    model.eval()
    return model.to(device)


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def windows(length: int) -> list[int]:
    padded = length + 2 * PAD
    last = padded - WINDOW_LENGTH
    starts = list(range(0, last + 1, STRIDE))
    if starts[-1] != last:
        starts.append(last)
    return starts


def lift(model: nn.Module, model_input: np.ndarray, device: torch.device, batch_size: int = 2) -> tuple[np.ndarray, int]:
    sequence = np.asarray(model_input, dtype=np.float32)
    padded = np.pad(sequence, ((PAD, PAD), (0, 0), (0, 0)), mode="reflect" if len(sequence) > 1 else "edge")
    starts = windows(len(sequence))
    weights = (0.05 + 0.95 * np.hanning(WINDOW_LENGTH)).astype(np.float32)
    accum = np.zeros((len(padded), 17, 3), dtype=np.float64)
    weight_sum = np.zeros((len(padded), 1, 1), dtype=np.float64)
    with torch.inference_mode():
        for offset in range(0, len(starts), batch_size):
            batch_starts = starts[offset:offset + batch_size]
            batch_np = np.stack([padded[start:start + WINDOW_LENGTH] for start in batch_starts])
            batch = torch.from_numpy(batch_np).to(device)
            prediction = model(batch)
            # Flip TTA matches the frozen XS Stage2A path.
            prediction = 0.5 * (prediction + flip_h36m(model(flip_h36m(batch))))
            prediction = prediction - prediction[..., 0:1, :]
            values = prediction.detach().cpu().numpy()
            for local, start in enumerate(batch_starts):
                accum[start:start + WINDOW_LENGTH] += values[local] * weights[:, None, None]
                weight_sum[start:start + WINDOW_LENGTH] += weights[:, None, None]
    fused = (accum / weight_sum).astype(np.float32)[PAD:PAD + len(sequence)]
    fused -= fused[:, 0:1]
    if fused.shape != (len(sequence), 17, 3) or not np.isfinite(fused).all():
        raise RuntimeError(f"invalid Small output shape/values: {fused.shape}")
    return fused, len(starts)


def load_foundation(path: Path) -> dict[str, np.ndarray]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Foundation cache must be a dict: {path}")
    def arr(name: str, dtype: Any) -> np.ndarray:
        value = payload[name]
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=dtype)
    keypoints = arr("keypoints", np.float32)
    if keypoints.shape[-1] == 3:
        confidence = keypoints[..., 2]
        keypoints = keypoints[..., :2]
    else:
        confidence = arr("keypoint_confidence", np.float32)
    extra = payload.get("keypoint_confidence")
    if extra is not None:
        extra = np.asarray(extra.detach().cpu().numpy() if hasattr(extra, "detach") else extra, dtype=np.float32)
        if extra.shape == confidence.shape:
            confidence = confidence * extra
    return {"keypoints": keypoints, "confidence": np.clip(confidence, 0, 1),
            "timestamps": arr("timestamp", np.float64), "source_frame_index": arr("source_frame_index", np.int64)}


def video_size(path: Path) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(path)); width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
    return width, height


def write_case(case: str, cfg: dict[str, Any], foundation: dict[str, np.ndarray], model: nn.Module, device: torch.device, batch_size: int) -> dict[str, Any]:
    timestamps = foundation["timestamps"]
    # Use the already-locked baseline source-frame set so every model sees
    # exactly the same Foundation frames (the nominal times are rounded in
    # the user-facing case names for test3/test5).
    with np.load(cfg["baseline_motion"], allow_pickle=False) as baseline:
        target_frames = np.asarray(baseline["source_frame_index"], dtype=np.int64)
    frame_lookup = {int(frame): i for i, frame in enumerate(foundation["source_frame_index"])}
    missing = [int(frame) for frame in target_frames if int(frame) not in frame_lookup]
    if missing:
        raise ValueError(f"{case}: baseline frame set missing from Foundation cache: {missing[:5]}")
    selected = np.asarray([frame_lookup[int(frame)] for frame in target_frames], dtype=np.int64)
    if len(selected) < 2:
        raise ValueError(f"{case}: requested segment has no cached Foundation frames")
    keypoints = foundation["keypoints"][selected]
    confidence = foundation["confidence"][selected]
    width, height = video_size(cfg["video"])
    model_input, hconf = build_lifter_input(keypoints, confidence, width, height)
    started = time.perf_counter()
    raw, window_count = lift(model, model_input, device, batch_size=batch_size)
    inference_seconds = time.perf_counter() - started
    canonical = canonicalize(raw, hconf)
    metrics = build_quality_metrics(canonical, timestamps[selected], model_input[..., :2], hconf)
    out = EXP_ROOT / case
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "small_pose3d_raw.npz"
    pose_path = out / "pose3d" / "pose3d.npz"
    pose_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(raw_path, timestamp=timestamps[selected], source_frame_index=foundation["source_frame_index"][selected],
                        joints_3d=raw, confidence=hconf, normalized_h36m_2d=model_input[..., :2],
                        source_2d=np.array(str(cfg["video"])), model_name=np.array("MotionAGFormer-S"),
                        joint_convention=np.array("H36M17"), frame_length=np.int64(WINDOW_LENGTH),
                        window_stride=np.int64(STRIDE), flip_tta=np.array(True), coordinate_system=np.array("camera_oriented_root_relative_nonmetric"))
    np.savez_compressed(pose_path, timestamp=timestamps[selected], source_frame_index=foundation["source_frame_index"][selected],
                        joints_3d=canonical.joints_3d, joints_3d_raw_root_relative=raw,
                        joints_3d_raw_stabilized=canonical.raw_stabilized_joints_3d, confidence=hconf,
                        root_joint_index=np.int64(0), root_joint_name=np.array("pelvis"), body_scale=np.float32(canonical.body_scale),
                        canonical_rotation_basis=canonical.rotation_basis, source_2d=np.array(str(cfg["video"])),
                        model_name=np.array("MotionAGFormer-S"), joint_convention=np.array("H36M17"),
                        coordinate_system=np.array("canonical_body_space_root_relative_unit_torso"), world_coordinates_recovered=np.array(False))
    report = {"case": case, "segment_requested_sec": [cfg["start"], cfg["end"]],
              "segment_actual_sec": [float(timestamps[selected[0]]), float(timestamps[selected[-1]])], "frames": int(len(selected)),
              "model": {"name": "MotionAGFormer-S", "official_config": "configs/h36m/MotionAGFormer-small.yaml", "layers": 26, "frame_length": WINDOW_LENGTH, "stride": STRIDE, "flip_tta": True, "checkpoint": str(CHECKPOINT), "checkpoint_sha256": sha256(CHECKPOINT), "checkpoint_bytes": CHECKPOINT.stat().st_size},
              "input": {"foundation_cache": str((ROOT / "worker" / "ai4snow" / "stage2A" / "output" / case / "foundation" / "pose_sequence.pt").resolve()), "fields": ["keypoints", "confidence", "timestamps", "source_frame_index"], "adapter": "existing COCO17->H36M17 + width-preserving normalization"},
              "runtime": {"device": str(device), "inference_seconds": inference_seconds, "windows": window_count},
              "quality_metrics": metrics, "outputs": {"small_pose3d_raw": str(raw_path.resolve()), "pose3d": str(pose_path.resolve())}}
    (out / "inference.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"case": case, "frames": len(selected), "windows": window_count, "seconds": inference_seconds, "raw": str(raw_path)}, ensure_ascii=False), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    device = resolve_device(args.device)
    if device.type == "mps":
        torch.set_float32_matmul_precision("high")
    load_started = time.perf_counter(); model = load_small(device); sync(device); load_seconds = time.perf_counter() - load_started
    reports = {}
    for case, cfg in CASES.items():
        cache = ROOT / "worker" / "ai4snow" / "stage2A" / "output" / case / "foundation" / "pose_sequence.pt"
        if not cache.is_file():
            raise FileNotFoundError(cache)
        reports[case] = write_case(case, cfg, load_foundation(cache), model, device, args.batch_size)
    summary = {"model_load_seconds": load_seconds, "device": str(device), "checkpoint": str(CHECKPOINT.resolve()), "cases": reports}
    (EXP_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
