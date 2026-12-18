"""Official MotionBERT-Lite checkpoint wrapper for Foundation PoseSequence."""

from __future__ import annotations

import hashlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from temporal_blender import blend_precomputed_windows, plan_windows


AI4SNOW_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPSTREAM = AI4SNOW_ROOT / "model/human_modeling/motionbert/upstream"
DEFAULT_CHECKPOINT = (
    DEFAULT_UPSTREAM
    / "checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "9811155371db4ca5d20f31a36a232d41012e12e1333882888a564d741861148f"
)
LEFT_JOINTS = (4, 5, 6, 11, 12, 13)
RIGHT_JOINTS = (1, 2, 3, 14, 15, 16)


@dataclass(frozen=True, slots=True)
class LiftingResult:
    joints_native: np.ndarray
    window_slices: tuple[slice, ...]
    model_load_seconds: float
    inference_seconds: float
    blending_seconds: float
    device: str
    flip_tta: bool
    parameter_count: int
    mps_current_allocated_mb: float | None
    mps_driver_allocated_mb: float | None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _flip_h36m(data: torch.Tensor) -> torch.Tensor:
    flipped = data.clone()
    flipped[..., 0] *= -1
    flipped[..., LEFT_JOINTS + RIGHT_JOINTS, :] = flipped[
        ..., RIGHT_JOINTS + LEFT_JOINTS, :
    ]
    return flipped


class MotionBERTLiteLifter:
    def __init__(
        self,
        *,
        device: str = "auto",
        upstream: Path = DEFAULT_UPSTREAM,
        checkpoint: Path = DEFAULT_CHECKPOINT,
        flip_tta: bool = True,
    ) -> None:
        self.upstream = Path(upstream).resolve()
        self.checkpoint = Path(checkpoint).resolve()
        self.device = self._resolve_device(device)
        self.flip_tta = bool(flip_tta)
        self.model, self.model_load_seconds = self._load_model()

    @staticmethod
    def _resolve_device(requested: str) -> str:
        if requested == "auto":
            if torch.backends.mps.is_available():
                return "mps"
            if torch.cuda.is_available():
                return "cuda"
            return "cpu"
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if requested not in {"cpu", "mps", "cuda"}:
            raise ValueError(f"unsupported device: {requested}")
        return requested

    def _load_model(self) -> tuple[torch.nn.Module, float]:
        if not self.checkpoint.is_file():
            raise FileNotFoundError(self.checkpoint)
        actual_hash = _sha256(self.checkpoint)
        if actual_hash != EXPECTED_CHECKPOINT_SHA256:
            raise RuntimeError(f"MotionBERT checkpoint SHA-256 mismatch: {actual_hash}")
        if str(self.upstream) not in sys.path:
            sys.path.insert(0, str(self.upstream))
        from lib.model.DSTformer import DSTformer

        started = time.perf_counter()
        model = DSTformer(
            dim_in=3,
            dim_out=3,
            dim_feat=256,
            dim_rep=512,
            depth=5,
            num_heads=8,
            mlp_ratio=4,
            num_joints=17,
            maxlen=243,
        )
        payload = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        state_dict = {
            name.removeprefix("module."): value
            for name, value in payload["model_pos"].items()
        }
        model.load_state_dict(state_dict, strict=True)
        model.eval().to(self.device)
        return model, time.perf_counter() - started

    def _synchronize(self) -> None:
        if self.device == "mps":
            torch.mps.synchronize()
        elif self.device == "cuda":
            torch.cuda.synchronize()

    def _infer_one(self, batch_numpy: np.ndarray) -> np.ndarray:
        batch = torch.from_numpy(batch_numpy).to(self.device)
        with torch.inference_mode():
            prediction = self.model(batch)
            if self.flip_tta:
                flipped_prediction = _flip_h36m(self.model(_flip_h36m(batch)))
                prediction = (prediction + flipped_prediction) / 2.0
        self._synchronize()
        return prediction.cpu().numpy()

    def lift(self, normalized_h36m17: np.ndarray) -> LiftingResult:
        motion = np.asarray(normalized_h36m17, dtype=np.float32)
        if motion.ndim != 3 or motion.shape[1:] != (17, 3):
            raise ValueError(f"MotionBERT input must be [T,17,3], got {motion.shape}")

        clips = plan_windows(len(motion))
        predictions: list[np.ndarray] = []
        inference_started = time.perf_counter()
        for clip in clips:
            predictions.append(self._infer_one(motion[None, clip]))
        inference_seconds = time.perf_counter() - inference_started

        blending_started = time.perf_counter()
        blended, checked_clips = blend_precomputed_windows(motion, predictions)
        blending_seconds = time.perf_counter() - blending_started

        current_mps = None
        driver_mps = None
        if self.device == "mps":
            current_mps = torch.mps.current_allocated_memory() / (1024**2)
            driver_mps = torch.mps.driver_allocated_memory() / (1024**2)
        return LiftingResult(
            joints_native=blended,
            window_slices=checked_clips,
            model_load_seconds=self.model_load_seconds,
            inference_seconds=inference_seconds,
            blending_seconds=blending_seconds,
            device=self.device,
            flip_tta=self.flip_tta,
            parameter_count=sum(p.numel() for p in self.model.parameters()),
            mps_current_allocated_mb=current_mps,
            mps_driver_allocated_mb=driver_mps,
        )

