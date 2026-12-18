"""MotionAGFormer-XS sliding-window inference for Stage2A."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MOTIONAGFORMER_AUDIT_DIR = PROJECT_ROOT / "experiments" / "human_modeling" / "motionagformer"
if str(MOTIONAGFORMER_AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(MOTIONAGFORMER_AUDIT_DIR))

# Reuse the exact Stage1 official-compatible mapping, normalization, checkpoint
# loader, and flip convention. Do not duplicate COCO17 -> H36M17 rules here.
from adapter import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    build_lifter_input,
    flip_h36m,
    load_motionagformer_xs,
    resolve_device,
)


WINDOW_LENGTH = 27
DEFAULT_STRIDE = 9
BOUNDARY_PAD = WINDOW_LENGTH // 2


@dataclass(frozen=True)
class LiftResult:
    joints_3d: np.ndarray
    confidence: np.ndarray
    normalized_h36m_2d: np.ndarray
    device: str
    window_count: int
    window_length: int
    window_stride: int
    model_load_seconds: float
    inference_seconds: float
    flip_augmentation: bool


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def make_window_starts(padded_length: int, stride: int) -> list[int]:
    if padded_length < WINDOW_LENGTH:
        raise ValueError("padded sequence is shorter than one window")
    if stride < 1 or stride > WINDOW_LENGTH:
        raise ValueError(f"stride must be in [1,{WINDOW_LENGTH}]")
    last = padded_length - WINDOW_LENGTH
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def fusion_weights() -> np.ndarray:
    """Raised-Hann weights with non-zero endpoints for robust overlap fusion."""

    weights = np.hanning(WINDOW_LENGTH).astype(np.float32)
    return 0.05 + 0.95 * weights


@torch.inference_mode()
def sliding_window_inference(
    model: torch.nn.Module,
    model_input: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
    stride: int,
    flip_augmentation: bool,
) -> tuple[np.ndarray, int]:
    """Infer all frames with reflection padding and weighted overlap fusion."""

    sequence = np.asarray(model_input, dtype=np.float32)
    if sequence.ndim != 3 or sequence.shape[1:] != (17, 3):
        raise ValueError(f"model_input must be [T,17,3], got {sequence.shape}")
    if len(sequence) < 2:
        padded = np.pad(sequence, ((BOUNDARY_PAD, BOUNDARY_PAD), (0, 0), (0, 0)), mode="edge")
    else:
        padded = np.pad(sequence, ((BOUNDARY_PAD, BOUNDARY_PAD), (0, 0), (0, 0)), mode="reflect")
    starts = make_window_starts(len(padded), stride)
    weights = fusion_weights()
    accumulator = np.zeros((len(padded), 17, 3), dtype=np.float64)
    weight_sum = np.zeros((len(padded), 1, 1), dtype=np.float64)

    for batch_start in range(0, len(starts), batch_size):
        batch_starts = starts[batch_start:batch_start + batch_size]
        windows = np.stack([padded[start:start + WINDOW_LENGTH] for start in batch_starts])
        batch = torch.from_numpy(windows).to(device)
        prediction = model(batch)
        if flip_augmentation:
            prediction = 0.5 * (prediction + flip_h36m(model(flip_h36m(batch))))
        prediction = prediction - prediction[..., 0:1, :]
        prediction_np = prediction.cpu().numpy()
        for local_index, start in enumerate(batch_starts):
            accumulator[start:start + WINDOW_LENGTH] += prediction_np[local_index] * weights[:, None, None]
            weight_sum[start:start + WINDOW_LENGTH] += weights[:, None, None]

    if np.any(weight_sum <= 0):
        raise RuntimeError("sliding-window fusion left uncovered frames")
    fused = (accumulator / weight_sum).astype(np.float32)
    fused = fused[BOUNDARY_PAD:BOUNDARY_PAD + len(sequence)]
    fused -= fused[:, 0:1]
    return fused, len(starts)


def lift_foundation_pose(
    keypoints: np.ndarray,
    confidence: np.ndarray,
    *,
    width: int,
    height: int,
    device_name: str = "auto",
    batch_size: int = 4,
    stride: int = DEFAULT_STRIDE,
    flip_augmentation: bool = True,
) -> LiftResult:
    """Adapt Foundation COCO17 and run official MotionAGFormer-XS weights."""

    device = resolve_device(device_name)
    model_input, h36m_confidence = build_lifter_input(keypoints, confidence, width, height)
    load_start = time.perf_counter()
    model = load_motionagformer_xs(
        checkpoint_path=DEFAULT_CHECKPOINT,
        device=device,
        portable_gcn_patch=device.type == "mps",
    )
    synchronize(device)
    model_load_seconds = time.perf_counter() - load_start

    inference_start = time.perf_counter()
    joints_3d, window_count = sliding_window_inference(
        model,
        model_input,
        device=device,
        batch_size=batch_size,
        stride=stride,
        flip_augmentation=flip_augmentation,
    )
    synchronize(device)
    inference_seconds = time.perf_counter() - inference_start
    if joints_3d.shape != (len(keypoints), 17, 3) or not np.isfinite(joints_3d).all():
        raise RuntimeError(f"invalid MotionAGFormer output: {joints_3d.shape}")
    return LiftResult(
        joints_3d=joints_3d,
        confidence=h36m_confidence.astype(np.float32),
        normalized_h36m_2d=model_input[..., :2].astype(np.float32),
        device=str(device),
        window_count=window_count,
        window_length=WINDOW_LENGTH,
        window_stride=stride,
        model_load_seconds=model_load_seconds,
        inference_seconds=inference_seconds,
        flip_augmentation=flip_augmentation,
    )

