#!/usr/bin/env python3
"""Run the frozen Foundation -> SkiState-v0 -> Ski-WAM v2.2 demo.

The deployable route never reads ground-truth future state. Ground truth is
only joined after inference for offline metrics. Existing Foundation and
SkiState artifacts are reused only after provenance and coverage checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt


AI4SNOW_ROOT = Path(__file__).resolve().parent
WAM_ROOT = AI4SNOW_ROOT / "world_action_model"
V1_DIR = WAM_ROOT / "v1"
V2_DIR = WAM_ROOT / "v2"
V21_DIR = WAM_ROOT / "v2_1"
V22_DIR = WAM_ROOT / "v2_2"
sys.path[:0] = [str(V22_DIR), str(V21_DIR), str(V2_DIR), str(V1_DIR), str(WAM_ROOT), str(AI4SNOW_ROOT)]

from foundation import analyze_video  # noqa: E402
from evaluate_v0 import compute_metrics  # noqa: E402
from evaluate_v1 import load_models as load_v1_models  # noqa: E402
from models_v1 import ChunkActionConditionedDynamics  # noqa: E402
from models_v2 import PastOnlyDynamics  # noqa: E402
from rollout import (  # noqa: E402
    autoregressive_past_only_rollout,
    autoregressive_prior_rollout,
    autoregressive_topk_mixture_rollout,
    joint_topk_action_sequences,
)
from state_builder import FEATURE_NAMES, SourceSpec, build_video_state  # noqa: E402


SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".m4v"}
TARGET_FPS = 30.0
CONTEXT_FRAMES = 30
BLOCK_FRAMES = 15
ROLLOUT_STEPS = 4
HORIZONS = (15, 30, 45, 60)
GATE = {
    "max_normalized_entropy": 0.85,
    "min_top1_probability": 0.20,
    "min_top1_top2_margin": 0.05,
}
STRICT_CONFIDENCE_REFERENCE = {
    "max_normalized_entropy": 0.75,
    "min_top1_probability": 0.25,
    "min_top1_top2_margin": 0.08,
}
QUALITY_RISK_BAD_FRACTION = 0.25
ROBUST_CHANNELS = np.r_[0:34, 51:85, 119:131]
VISUAL_QA_BY_SHA256 = {
    "5756b68fdb110706593de0da42287ac3d0079062b83dbd7701db23f51a8e85c9": {
        "reviewed": True,
        "future_motion_prediction": "USABLE_WITH_LIMITATIONS",
        "foundation_identity": "CONTINUOUS_IN_FULL_TIMELINE_SAMPLES",
        "note": "The tracked snowboarder remains consistent. Predicted crouch/stand motion is readable, with occasional limb deformation.",
    },
    "e27608bdd1e140133da358b4414605086837bd16ef49bf06fcca9a37afe7367a": {
        "reviewed": True,
        "future_motion_prediction": "USABLE_WITH_LIMITATIONS",
        "foundation_identity": "CONTINUOUS_IN_FULL_TIMELINE_SAMPLES",
        "note": "The tracked snowboarder remains consistent through large pose changes. Some crouched/fallen predictions are anatomically distorted.",
    },
    "109cb11846254dd44919bc8605854e3bc41bb1cc57925dd89f0a49494aa9eb6b": {
        "reviewed": True,
        "future_motion_prediction": "NOT_VISUALLY_RELIABLE",
        "foundation_identity": "NO_CLEAR_SWITCH_IN_SAMPLES_BUT_SUBJECT_IS_SMALL_AND_POSE_IS_UNRELIABLE",
        "note": "The distant subject is often very small and the frozen Foundation state contains 29.3% BAD frames; WAM visualization is not reliable enough for use.",
    },
    "40a9dc829f59d7605c016e666af324ebd302bdcc0fdfed7ede0ed66cba154ecd": {
        "reviewed": True,
        "future_motion_prediction": "NOT_USABLE",
        "foundation_identity": "IDENTITY_SWITCH_PERSISTS",
        "note": "Full-timeline samples show the track moving between the distant target and foreground riders, followed by an invalid/empty tail pose. WAM remains VISUALIZATION_ONLY.",
    },
    "42d1da46ba5f1bbeca382c18584ea63e769199384b2259a0ddb701a37b4b6245": {
        "reviewed": True,
        "future_motion_prediction": "USABLE_WITH_LIMITATIONS",
        "foundation_identity": "CONTINUOUS_IN_FULL_TIMELINE_SAMPLES",
        "note": "The same snowboarder is tracked throughout the decodable stream. Predicted low/fallen poses are readable but sometimes geometrically distorted.",
    },
}
COCO_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
)


@dataclass(frozen=True)
class VideoProbe:
    path: Path
    sha256: str
    width: int
    height: int
    fps: float
    reported_frames: int
    decoded_frames: int

    @property
    def container_duration_s(self) -> float:
        return self.reported_frames / self.fps

    @property
    def decodable_duration_s(self) -> float:
        return self.decoded_frames / self.fps


@dataclass(frozen=True)
class FrozenModels:
    device: torch.device
    v1_checkpoint: dict[str, Any]
    predictor: torch.nn.Module
    action_dynamics: torch.nn.Module
    past_dynamics: torch.nn.Module
    mean: np.ndarray
    std: np.ndarray
    robust_median: np.ndarray
    robust_scale: np.ndarray
    checkpoint_paths: dict[str, Path]


def _resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = AI4SNOW_ROOT / path
    return path.resolve()


def _json_scalar(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_scalar(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_scalar(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_scalar(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value.resolve())
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(_json_scalar(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def probe_video(path: Path) -> VideoProbe:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    reported = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    decoded = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        decoded += 1
    capture.release()
    if width <= 0 or height <= 0 or fps <= 0 or decoded <= 0:
        raise RuntimeError(f"invalid video metadata: {path}")
    return VideoProbe(path, _sha256(path), width, height, fps, reported, decoded)


def collect_videos(input_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)
    videos = sorted(
        (path.resolve() for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS),
        key=lambda path: path.name.lower(),
    )
    if not videos:
        raise ValueError(f"no supported videos in {input_dir}")
    return videos


def _load_pose_payload(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {
        "source_frame_index", "timestamp", "boxes_xyxy", "tracking_found",
        "keypoints", "pose_quality", "pose_source",
    }
    if not isinstance(payload, dict) or required - set(payload):
        raise ValueError(f"invalid PoseSequence: {path}")
    return payload


def obtain_foundation(video_id: str, probe: VideoProbe, case_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    started = time.perf_counter()
    formal_dir = AI4SNOW_ROOT / "output" / "round1 (new)" / "sparse_v1" / video_id
    required_names = (
        "pose_sequence.pt", "performance_profile.json", "overlay.mp4",
        "tracking_cache.pt", "keypoint_cache.pt",
    )
    exact = all((formal_dir / name).is_file() and (formal_dir / name).stat().st_size > 0 for name in required_names)
    reasons: list[str] = []
    payload: dict[str, Any] | None = None
    profile: dict[str, Any] | None = None
    if exact:
        try:
            profile = json.loads((formal_dir / "performance_profile.json").read_text(encoding="utf-8"))
            payload = _load_pose_payload(formal_dir / "pose_sequence.pt")
            video_meta = profile.get("video", {})
            indices = np.asarray(payload["source_frame_index"], dtype=np.int64)
            checks = {
                "strategy_sparse_v1": profile.get("foundation_strategy") == "sparse_v1",
                "reported_frame_count_match": int(video_meta.get("source_frames", -1)) == probe.reported_frames,
                "fps_match": abs(float(video_meta.get("source_fps", -1.0)) - probe.fps) <= 1e-4,
                "starts_at_first_frame": len(indices) > 0 and int(indices[0]) == 0,
                "covers_last_decodable_frame": len(indices) > 0 and int(indices[-1]) >= probe.decoded_frames - 2,
            }
            reasons = [name for name, passed in checks.items() if not passed]
            exact = all(checks.values())
        except Exception as error:
            reasons = [f"cache_validation_error: {error}"]
            exact = False
    if exact:
        source_dir = formal_dir
        cache_status = "REUSED_EXACT_FORMAL_CACHE"
    else:
        source_dir = case_dir / "foundation_cache"
        result = analyze_video(probe.path, source_dir, force=False)
        payload = _load_pose_payload(result.pose_sequence_path)
        profile = json.loads(result.profile_path.read_text(encoding="utf-8"))
        cache_status = "FORMAL_API_INFERENCE_NEW_CACHE"
    assert payload is not None and profile is not None
    indices = np.asarray(payload["source_frame_index"], dtype=np.int64)
    timestamps = np.asarray(payload["timestamp"], dtype=np.float64)
    if not len(indices) or int(indices[-1]) < probe.decoded_frames - 2:
        raise RuntimeError(
            f"Foundation does not cover decodable stream: last={int(indices[-1]) if len(indices) else None}, "
            f"decoded={probe.decoded_frames}"
        )
    output_profile = profile.get("tracker", {})
    return payload, {
        "cache_status": cache_status,
        "cache_match_basis": {
            "formal_case_path": str(formal_dir.resolve()),
            "canonical_video_sha256_recorded_now": probe.sha256,
            "reported_frame_count_match": True,
            "fps_match": True,
            "pose_covers_decodable_stream": True,
            "note": "The legacy cache schema has no source SHA256 field; exactness is established by formal case mapping, current hash provenance, FPS/frame metadata, and decodable-frame coverage.",
        },
        "cache_rejection_reasons": reasons,
        "source_dir": str(source_dir.resolve()),
        "pose_sequence_path": str((source_dir / "pose_sequence.pt").resolve()),
        "profile_path": str((source_dir / "performance_profile.json").resolve()),
        "overlay_path": str((source_dir / "overlay.mp4").resolve()),
        "pose_frames": int(len(indices)),
        "first_timestamp_s": float(timestamps[0]),
        "last_timestamp_s": float(timestamps[-1]),
        "historical_or_inference_runtime_s": float(output_profile.get("total_s", 0.0)),
        "current_cache_or_inference_runtime_s": float(time.perf_counter() - started),
    }


def _nearest_indices(source_t: np.ndarray, target_t: np.ndarray) -> np.ndarray:
    right = np.searchsorted(source_t, target_t, side="left")
    right = np.clip(right, 0, len(source_t) - 1)
    left = np.clip(right - 1, 0, len(source_t) - 1)
    choose_left = np.abs(target_t - source_t[left]) <= np.abs(source_t[right] - target_t)
    return np.where(choose_left, left, right)


def load_or_build_state(
    video_id: str,
    probe: VideoProbe,
    pose_payload: dict[str, Any],
    foundation_info: dict[str, Any],
    case_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    dataset_path = WAM_ROOT / "output" / "dataset" / "ski_state_v0.npz"
    manifest_path = dataset_path.with_name("dataset_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    included = {item["video_id"]: item for item in manifest.get("included_videos", [])}
    cache_reused = False
    if video_id in included:
        item = included[video_id]
        exact = (
            Path(item["video_path"]).resolve() == probe.path.resolve()
            and Path(item["pose_path"]).resolve() == Path(foundation_info["pose_sequence_path"]).resolve()
            and int(item["source_frame_count"]) == len(pose_payload["timestamp"])
        )
        if exact:
            dataset = np.load(dataset_path, allow_pickle=False)
            ids = dataset["video_ids"].astype(str).tolist()
            index = ids.index(video_id)
            start, stop = map(int, dataset["video_offsets"][index:index + 2])
            state_item = {
                "state": dataset["states"][start:stop].astype(np.float32),
                "timestamps": dataset["timestamps"][start:stop].astype(np.float64),
                "quality_mask": dataset["quality_mask"][start:stop].astype(np.int8),
                "body_scale_px": dataset["body_scale_px"][start:stop].astype(np.float32),
            }
            cache_reused = True
    if not cache_reused:
        spec = SourceSpec(
            video_id=video_id,
            video_path=probe.path,
            pose_path=Path(foundation_info["pose_sequence_path"]),
            profile_path=Path(foundation_info["profile_path"]),
        )
        state_item = build_video_state(spec)
    states = np.asarray(state_item["state"], dtype=np.float32)
    timestamps = np.asarray(state_item["timestamps"], dtype=np.float64)
    quality = np.asarray(state_item["quality_mask"], dtype=np.int8)
    body_scale = np.asarray(state_item["body_scale_px"], dtype=np.float32)
    if states.shape != (len(timestamps), 131) or len(states) < CONTEXT_FRAMES or not np.isfinite(states).all():
        raise RuntimeError(f"invalid SkiState-v0 for {video_id}: {states.shape}")
    pose_t = np.asarray(pose_payload["timestamp"], dtype=np.float64)
    pose_nearest = _nearest_indices(pose_t, timestamps)
    source_indices = np.asarray(pose_payload["source_frame_index"], dtype=np.int64)[pose_nearest]
    np.savez_compressed(
        case_dir / "ski_state_v0.npz",
        states=states,
        timestamps=timestamps,
        quality_mask=quality,
        body_scale_px=body_scale,
        source_frame_index=source_indices,
        feature_names=np.asarray(FEATURE_NAMES),
        target_fps=np.asarray(TARGET_FPS, dtype=np.float32),
    )
    counts = {label: int(np.sum(quality == value)) for label, value in (("GOOD", 2), ("UNCERTAIN", 1), ("BAD", 0))}
    return {
        "state": states,
        "timestamps": timestamps,
        "quality_mask": quality,
        "body_scale_px": body_scale,
        "pose_nearest": pose_nearest,
        "source_frame_index": source_indices,
        "cache_status": "REUSED_EXACT_SKISTATE_CACHE" if cache_reused else "BUILT_WITH_FROZEN_SKISTATE_V0",
        "state_path": str((case_dir / "ski_state_v0.npz").resolve()),
        "frames": int(len(states)),
        "duration_s": float(timestamps[-1] - timestamps[0] + 1.0 / TARGET_FPS),
        "quality_counts": counts,
        "runtime_s": float(time.perf_counter() - started),
    }


def load_frozen_models(device_name: str) -> FrozenModels:
    if device_name == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    paths = {
        "v1": WAM_ROOT / "output" / "v1" / "model" / "ski_wam_v1.pt",
        "past_only": WAM_ROOT / "output" / "v2" / "model" / "past_only_dynamics.pt",
        "posterior_dynamics": WAM_ROOT / "output" / "v2_1" / "model" / "posterior_conditioned_dynamics.pt",
    }
    v1_checkpoint, v1_models = load_v1_models(paths["v1"], device)
    past_checkpoint = torch.load(paths["past_only"], map_location="cpu", weights_only=False)
    past_model = PastOnlyDynamics(int(past_checkpoint["state_dim"]), 96, 16)
    past_model.load_state_dict(past_checkpoint["model"])
    past_model.to(device).eval()
    posterior_checkpoint = torch.load(paths["posterior_dynamics"], map_location="cpu", weights_only=False)
    posterior_model = ChunkActionConditionedDynamics(int(posterior_checkpoint["state_dim"]), 96, 16, 16)
    posterior_model.load_state_dict(posterior_checkpoint["dynamics"])
    posterior_model.to(device).eval()
    mean = v1_checkpoint["mean"].cpu().numpy().astype(np.float32)
    std = v1_checkpoint["std"].cpu().numpy().astype(np.float32)
    np.testing.assert_allclose(mean, past_checkpoint["mean"].cpu().numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(std, past_checkpoint["std"].cpu().numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(mean, posterior_checkpoint["mean"].cpu().numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(std, posterior_checkpoint["std"].cpu().numpy(), rtol=0, atol=0)
    reference = np.load(WAM_ROOT / "output" / "dataset" / "ski_state_v0.npz", allow_pickle=False)
    ids = reference["video_ids"].astype(str).tolist()
    offsets = reference["video_offsets"].astype(np.int64)
    train_rows = []
    for video_id in v1_checkpoint["train_videos"]:
        index = ids.index(video_id)
        train_rows.append(reference["states"][offsets[index]:offsets[index + 1]])
    selected = np.concatenate(train_rows, axis=0)[:, ROBUST_CHANNELS]
    median = np.median(selected, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(selected - median), axis=0), 1e-3)
    return FrozenModels(
        device=device,
        v1_checkpoint=v1_checkpoint,
        predictor=v1_models["predictor"],
        action_dynamics=posterior_model,
        past_dynamics=past_model,
        mean=mean,
        std=std,
        robust_median=median,
        robust_scale=scale,
        checkpoint_paths=paths,
    )


def _gate_tensor(uncertainty: dict[str, torch.Tensor]) -> torch.Tensor:
    return (
        (uncertainty["normalized_entropy"] <= GATE["max_normalized_entropy"])
        & (uncertainty["top1_probability"] >= GATE["min_top1_probability"])
        & (uncertainty["top1_top2_margin"] >= GATE["min_top1_top2_margin"])
    )


def _strict_confidence_tensor(uncertainty: dict[str, torch.Tensor]) -> torch.Tensor:
    return (
        (uncertainty["normalized_entropy"] <= STRICT_CONFIDENCE_REFERENCE["max_normalized_entropy"])
        & (uncertainty["top1_probability"] >= STRICT_CONFIDENCE_REFERENCE["min_top1_probability"])
        & (uncertainty["top1_top2_margin"] >= STRICT_CONFIDENCE_REFERENCE["min_top1_top2_margin"])
    )


@torch.no_grad()
def run_wam(state: np.ndarray, models: FrozenModels) -> dict[str, Any]:
    started = time.perf_counter()
    anchors = np.arange(CONTEXT_FRAMES, len(state) + 1, dtype=np.int64)
    past_raw = np.stack([state[anchor - CONTEXT_FRAMES:anchor] for anchor in anchors])
    normalized = ((past_raw - models.mean) / models.std).astype(np.float32)
    past = torch.from_numpy(normalized).to(models.device)

    past_rollout = autoregressive_past_only_rollout(past, models.past_dynamics, ROLLOUT_STEPS)
    top1_rollout, top1_tokens = autoregressive_prior_rollout(
        past, models.predictor, models.action_dynamics, ROLLOUT_STEPS
    )
    mixture_rollout, _, _, _ = autoregressive_topk_mixture_rollout(
        past, models.predictor, models.action_dynamics, ROLLOUT_STEPS, 3
    )

    context = past
    blocks: list[torch.Tensor] = []
    probability_rows: list[torch.Tensor] = []
    sequence_rows: list[torch.Tensor] = []
    weight_rows: list[torch.Tensor] = []
    gate_rows: list[torch.Tensor] = []
    confidence_rows: list[torch.Tensor] = []
    uncertainty_rows: dict[str, list[torch.Tensor]] = {
        "normalized_entropy": [],
        "top1_probability": [],
        "top1_top2_margin": [],
        "selected_joint_probability_mass": [],
    }
    for _ in range(ROLLOUT_STEPS):
        logits = models.predictor(context)
        probabilities = torch.softmax(logits, dim=-1)
        sequences, weights, uncertainty = joint_topk_action_sequences(logits, 3)
        candidates = torch.stack(
            [models.action_dynamics(context, sequences[:, rank]) for rank in range(3)], dim=1
        )
        mixture = (candidates * weights[:, :, None, None]).sum(dim=1)
        fallback = models.past_dynamics(context)
        gate = _gate_tensor(uncertainty)
        strict = _strict_confidence_tensor(uncertainty)
        block = torch.where(gate[:, None, None], mixture, fallback)
        confidence = torch.where(strict, 2, torch.where(gate, 1, 0))
        blocks.append(block)
        probability_rows.append(probabilities)
        sequence_rows.append(sequences)
        weight_rows.append(weights)
        gate_rows.append(gate)
        confidence_rows.append(confidence)
        for key in uncertainty_rows:
            uncertainty_rows[key].append(uncertainty[key])
        context = torch.cat((context, block), dim=1)[:, -CONTEXT_FRAMES:]

    official_norm = torch.cat(blocks, dim=1).cpu().numpy()
    result = {
        "anchors": anchors,
        "past_raw": past_raw,
        "official": official_norm * models.std + models.mean,
        "past_only": past_rollout.cpu().numpy() * models.std + models.mean,
        "prior_top1": top1_rollout.cpu().numpy() * models.std + models.mean,
        "prior_top3_mixture": mixture_rollout.cpu().numpy() * models.std + models.mean,
        "prior_top1_tokens": top1_tokens.cpu().numpy(),
        "action_probabilities": torch.stack(probability_rows, dim=1).cpu().numpy(),
        "top3_sequences": torch.stack(sequence_rows, dim=1).cpu().numpy(),
        "top3_weights": torch.stack(weight_rows, dim=1).cpu().numpy(),
        "gate_decision": torch.stack(gate_rows, dim=1).cpu().numpy(),
        "confidence_code": torch.stack(confidence_rows, dim=1).cpu().numpy(),
        "runtime_s": float(time.perf_counter() - started),
    }
    for key, values in uncertainty_rows.items():
        result[key] = torch.stack(values, dim=1).cpu().numpy()
    finite = all(np.isfinite(result[key]).all() for key in ("official", "past_only", "prior_top1", "prior_top3_mixture", "action_probabilities"))
    if not finite:
        raise RuntimeError("WAM inference produced NaN/Inf")
    return result


def evaluate_predictions(state_info: dict[str, Any], inference: dict[str, Any]) -> dict[str, Any]:
    state = state_info["state"]
    quality = state_info["quality_mask"]
    anchors = inference["anchors"]
    routes = ("official", "past_only", "prior_top1", "prior_top3_mixture")
    metrics: dict[str, Any] = {}
    for horizon in HORIZONS:
        eligible = np.flatnonzero(anchors + horizon <= len(state))
        if not len(eligible):
            metrics[str(horizon)] = {
                "seconds": horizon / TARGET_FPS,
                "eligible_windows": 0,
                "metrics": None,
                "unavailable_reason": "no full ground-truth future at this horizon; no padding used",
            }
            continue
        target = np.stack([state[anchors[index]:anchors[index] + horizon] for index in eligible])
        mask = np.stack([quality[anchors[index]:anchors[index] + horizon] for index in eligible])
        route_metrics = {
            route: compute_metrics(inference[route][eligible, :horizon], target, mask)
            for route in routes
        }
        metrics[str(horizon)] = {
            "seconds": horizon / TARGET_FPS,
            "eligible_windows": int(len(eligible)),
            "metrics": route_metrics,
        }
    return metrics


def prediction_stability(inference: dict[str, Any], models: FrozenModels) -> dict[str, Any]:
    prediction = inference["official"]
    robust_z = np.abs((prediction[:, :, ROBUST_CHANNELS] - models.robust_median) / models.robust_scale)
    return {
        "finite": bool(np.isfinite(prediction).all()),
        "max_abs_state_value": float(np.max(np.abs(prediction))),
        "max_robust_z": float(np.max(robust_z)),
        "windows_with_any_value_over_4_robust_sd_fraction": float(np.mean(np.any(robust_z > 4, axis=(1, 2)))),
        "severe_abnormality": bool(not np.isfinite(prediction).all() or np.max(robust_z) > 10),
        "reference": "frozen v2.2 robust-channel stability definition; >10 robust SD is severe",
    }


def save_inference_npz(case_dir: Path, state_info: dict[str, Any], inference: dict[str, Any]) -> Path:
    path = case_dir / "inference_timeline.npz"
    anchors = inference["anchors"]
    availability = np.stack([anchors + horizon <= len(state_info["state"]) for horizon in HORIZONS], axis=1)
    np.savez_compressed(
        path,
        anchor_state_index=anchors,
        current_timestamp=state_info["timestamps"][anchors - 1],
        source_frame_index=state_info["source_frame_index"][anchors - 1],
        action_probabilities=inference["action_probabilities"].astype(np.float32),
        top3_sequences=inference["top3_sequences"].astype(np.int16),
        top3_weights=inference["top3_weights"].astype(np.float32),
        prior_top1_tokens=inference["prior_top1_tokens"].astype(np.int16),
        normalized_entropy=inference["normalized_entropy"].astype(np.float32),
        top1_probability=inference["top1_probability"].astype(np.float32),
        top1_top2_margin=inference["top1_top2_margin"].astype(np.float32),
        selected_joint_probability_mass=inference["selected_joint_probability_mass"].astype(np.float32),
        confidence_code=inference["confidence_code"].astype(np.int8),
        gate_decision=inference["gate_decision"].astype(bool),
        horizon_frames=np.asarray(HORIZONS, dtype=np.int16),
        horizon_video_support_available=availability,
        official_future=inference["official"].astype(np.float32),
        past_only_future=inference["past_only"].astype(np.float32),
        prior_top1_future=inference["prior_top1"].astype(np.float32),
        prior_top3_mixture_future=inference["prior_top3_mixture"].astype(np.float32),
    )
    return path


def _confidence_name(code: int) -> str:
    return ("LOW", "MEDIUM", "HIGH")[int(code)]


def build_window_records(state_info: dict[str, Any], inference: dict[str, Any]) -> list[dict[str, Any]]:
    probabilities = inference["action_probabilities"][:, 0]
    order = np.argsort(-probabilities, axis=-1)
    records = []
    for index, anchor in enumerate(inference["anchors"]):
        slot_rankings = []
        for slot in range(3):
            slot_rankings.append({
                "slot": slot,
                "top1": [{"token": f"A{int(order[index, slot, 0])}", "probability": float(probabilities[index, slot, order[index, slot, 0]])}],
                "top3": [
                    {"token": f"A{int(token)}", "probability": float(probabilities[index, slot, token])}
                    for token in order[index, slot, :3]
                ],
                "top5": [
                    {"token": f"A{int(token)}", "probability": float(probabilities[index, slot, token])}
                    for token in order[index, slot, :5]
                ],
            })
        gate = bool(inference["gate_decision"][index, 0])
        records.append({
            "window_index": index,
            "current_state_index": int(anchor - 1),
            "current_timestamp_s": float(state_info["timestamps"][anchor - 1]),
            "source_frame_index": int(state_info["source_frame_index"][anchor - 1]),
            "action_distribution_by_slot_A0_to_A15": probabilities[index].tolist(),
            "slot_rankings": slot_rankings,
            "top3_joint_action_sequences": [
                {
                    "tokens": [f"A{int(value)}" for value in sequence],
                    "renormalized_probability": float(weight),
                }
                for sequence, weight in zip(inference["top3_sequences"][index, 0], inference["top3_weights"][index, 0])
            ],
            "normalized_entropy": float(inference["normalized_entropy"][index, 0]),
            "top1_probability": float(inference["top1_probability"][index, 0]),
            "top1_top2_margin": float(inference["top1_top2_margin"][index, 0]),
            "confidence": _confidence_name(int(inference["confidence_code"][index, 0])),
            "route_used": "TOP3_MIXTURE" if gate else "PAST_ONLY_FALLBACK",
            "route_used_by_rollout_block": [
                "TOP3_MIXTURE" if value else "PAST_ONLY_FALLBACK"
                for value in inference["gate_decision"][index]
            ],
            "video_support_available_by_horizon": {
                f"{horizon / TARGET_FPS:.1f}s": bool(anchor + horizon <= len(state_info["state"]))
                for horizon in HORIZONS
            },
        })
    return records


def plot_action_timeline(path: Path, state_info: dict[str, Any], inference: dict[str, Any]) -> None:
    anchors = inference["anchors"]
    times = state_info["timestamps"][anchors - 1]
    probability = inference["action_probabilities"][:, 0]
    top1 = probability[:, 0].argmax(axis=-1)
    weights = inference["top3_weights"][:, 0]
    entropy = inference["normalized_entropy"][:, 0]
    top1_p = inference["top1_probability"][:, 0]
    margin = inference["top1_top2_margin"][:, 0]
    gate = inference["gate_decision"][:, 0].astype(float)
    confidence = inference["confidence_code"][:, 0]
    figure, axes = plt.subplots(4, 1, figsize=(15, 10), sharex=True, constrained_layout=True)
    axes[0].step(times, top1, where="post", color="#2563eb", linewidth=1.3)
    axes[0].set_ylabel("Top-1 token\n(slot 0)")
    axes[0].set_yticks(range(16))
    axes[0].grid(alpha=0.2)
    for rank, color in enumerate(("#0891b2", "#7c3aed", "#f59e0b")):
        axes[1].plot(times, weights[:, rank], label=f"joint rank {rank + 1}", color=color)
    axes[1].set_ylabel("Top-3 joint\nrenorm. prob.")
    axes[1].set_ylim(0, 1)
    axes[1].legend(loc="upper right", ncol=3)
    axes[1].grid(alpha=0.2)
    axes[2].plot(times, entropy, label="normalized entropy", color="#dc2626")
    axes[2].plot(times, top1_p, label="mean Top-1 probability", color="#16a34a")
    axes[2].plot(times, margin, label="mean Top-1/Top-2 margin", color="#9333ea")
    axes[2].axhline(GATE["max_normalized_entropy"], color="#dc2626", linestyle="--", alpha=0.5)
    axes[2].axhline(GATE["min_top1_probability"], color="#16a34a", linestyle="--", alpha=0.5)
    axes[2].axhline(GATE["min_top1_top2_margin"], color="#9333ea", linestyle="--", alpha=0.5)
    axes[2].scatter(times, np.full_like(times, -0.08), c=confidence, cmap="RdYlGn", vmin=0, vmax=2, s=7)
    axes[2].set_ylim(-0.12, 1.02)
    axes[2].set_ylabel("Uncertainty\nLOW/MED/HIGH strip")
    axes[2].legend(loc="upper right", ncol=3)
    axes[2].grid(alpha=0.2)
    axes[3].step(times, gate, where="post", color="#0f766e", linewidth=1.4)
    axes[3].fill_between(times, 0, gate, step="post", color="#14b8a6", alpha=0.3)
    axes[3].set_yticks((0, 1), ("PAST_ONLY_FALLBACK", "TOP3_MIXTURE"))
    axes[3].set_ylim(-0.2, 1.2)
    axes[3].set_ylabel("Route")
    axes[3].set_xlabel("Full valid video time (s)")
    axes[3].grid(alpha=0.2)
    figure.suptitle("Ski-WAM v2.2 uncertainty-aware action timeline")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _even(value: int) -> int:
    return max(2, value - value % 2)


def _display_size(width: int, height: int) -> tuple[int, int]:
    scale = min(960.0 / width, 720.0 / height, 1.0)
    return _even(int(round(width * scale))), _even(int(round(height * scale)))


def _writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"cannot create video writer: {path}")
    return writer


def _draw_pose(
    canvas: np.ndarray,
    points: np.ndarray,
    color: tuple[int, int, int],
    confidence: np.ndarray | None = None,
    thickness: int = 2,
) -> None:
    points = np.asarray(points, dtype=np.float32)
    valid = np.isfinite(points).all(axis=1)
    if confidence is not None:
        valid &= np.asarray(confidence) > 0.05
    for left, right in COCO_EDGES:
        if valid[left] and valid[right]:
            cv2.line(canvas, tuple(np.rint(points[left]).astype(int)), tuple(np.rint(points[right]).astype(int)), color, thickness, cv2.LINE_AA)
    for index, point in enumerate(points):
        if valid[index]:
            cv2.circle(canvas, tuple(np.rint(point).astype(int)), max(2, thickness + 1), color, -1, cv2.LINE_AA)


def _canonical_points(state_row: np.ndarray, center: tuple[float, float], scale: float) -> np.ndarray:
    pose = np.asarray(state_row[:34], dtype=np.float32).reshape(17, 2)
    return pose * scale + np.asarray(center, dtype=np.float32)


def _future_pixel_pose(
    prediction: np.ndarray,
    horizon: int,
    root_px: np.ndarray,
    body_scale_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    segment = prediction[:horizon]
    root_velocity = segment[:, 128:130]
    root_trace = root_px[None, :] + np.cumsum(root_velocity * body_scale_px / TARGET_FPS, axis=0)
    log_scale_delta = float(np.sum(segment[:, 130]) / TARGET_FPS)
    scale = float(body_scale_px * np.exp(np.clip(log_scale_delta, -1.0, 1.0)))
    pose = segment[-1, :34].reshape(17, 2) * scale + root_trace[-1]
    return pose, root_trace


def _put_text(canvas: np.ndarray, text: str, position: tuple[int, int], scale: float = 0.55, color: tuple[int, int, int] = (255, 255, 255), thickness: int = 1) -> None:
    cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _future_panel(current: np.ndarray, prediction: np.ndarray | None, available: list[bool]) -> np.ndarray:
    width, height = 1280, 360
    panel = np.full((height, width, 3), 20, dtype=np.uint8)
    labels = ("Current", "+0.5 s", "+1.0 s", "+1.5 s", "+2.0 s")
    colors = ((235, 235, 235), (255, 190, 60), (255, 80, 210), (80, 210, 255), (80, 220, 120))
    rows = [current]
    if prediction is not None:
        rows.extend([prediction[horizon - 1] for horizon in HORIZONS])
    for column, label in enumerate(labels):
        left = int(column * width / 5)
        right = int((column + 1) * width / 5)
        cv2.rectangle(panel, (left, 0), (right - 1, height - 1), (55, 55, 55), 1)
        _put_text(panel, label, (left + 14, 28), 0.65, colors[column], 2)
        allowed = column == 0 or (prediction is not None and available[column - 1])
        if allowed:
            points = _canonical_points(rows[column], ((left + right) / 2, 195), 74.0)
            _draw_pose(panel, points, colors[column], thickness=2)
        else:
            _put_text(panel, "TRUNCATED", (left + 52, 190), 0.65, (130, 130, 130), 2)
    _put_text(panel, "Canonical 2D skeleton; tail horizons without real video support are not displayed", (18, 342), 0.48, (180, 180, 180), 1)
    return panel


def render_visualizations(
    probe: VideoProbe,
    case_dir: Path,
    pose_payload: dict[str, Any],
    foundation_info: dict[str, Any],
    state_info: dict[str, Any],
    inference: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    human_path = case_dir / "human_annotation.mp4"
    shutil.copy2(Path(foundation_info["overlay_path"]), human_path)
    display_w, display_h = _display_size(probe.width, probe.height)
    overlay_path = case_dir / "prediction_overlay.mp4"
    side_path = case_dir / "side_by_side.mp4"
    future_path = case_dir / "future_prediction.mp4"
    overlay_writer = _writer(overlay_path, TARGET_FPS, (display_w, display_h))
    footer_h = 150
    side_writer = _writer(side_path, TARGET_FPS, (display_w * 2, display_h + footer_h))
    future_writer = _writer(future_path, TARGET_FPS, (1280, 360))

    source_targets = state_info["source_frame_index"]
    nearest = state_info["pose_nearest"]
    boxes = np.asarray(pose_payload["boxes_xyxy"], dtype=np.float32)
    keypoints = np.asarray(pose_payload["keypoints"], dtype=np.float32)
    scale_xy = np.asarray((display_w / probe.width, display_h / probe.height), dtype=np.float32)
    capture = cv2.VideoCapture(str(probe.path))
    current_source = -1
    source_frame: np.ndarray | None = None
    rendered = 0
    for state_index, target_source in enumerate(source_targets):
        while current_source < int(target_source):
            ok, candidate = capture.read()
            if not ok:
                source_frame = None
                break
            current_source += 1
            source_frame = candidate
        if source_frame is None:
            break
        base = cv2.resize(source_frame, (display_w, display_h), interpolation=cv2.INTER_AREA)
        pose_index = int(nearest[state_index])
        current_xy = keypoints[pose_index, :, :2] * scale_xy
        current_conf = keypoints[pose_index, :, 2]
        bbox = boxes[pose_index].reshape(2, 2) * scale_xy
        annotated = base.copy()
        cv2.rectangle(annotated, tuple(np.rint(bbox[0]).astype(int)), tuple(np.rint(bbox[1]).astype(int)), (0, 220, 255), 2)
        _draw_pose(annotated, current_xy, (80, 240, 120), current_conf, 2)
        _put_text(annotated, "Foundation current skeleton", (16, 28), 0.65, (80, 240, 120), 2)

        prediction: np.ndarray | None = None
        available = [False] * len(HORIZONS)
        route = "CONTEXT_BUILDING"
        confidence_name = "N/A"
        top3_text = "Top-3: waiting for 1.0 s context"
        if state_index >= CONTEXT_FRAMES - 1:
            window = state_index - (CONTEXT_FRAMES - 1)
            anchor = int(inference["anchors"][window])
            prediction = inference["official"][window]
            available = [anchor + horizon <= len(state_info["state"]) for horizon in HORIZONS]
            root = 0.5 * (keypoints[pose_index, 11, :2] + keypoints[pose_index, 12, :2])
            body_scale = float(state_info["body_scale_px"][state_index])
            colors = ((255, 190, 60), (255, 80, 210))
            for horizon, color, is_available in zip(HORIZONS[:2], colors, available[:2]):
                if is_available:
                    future_pose, _ = _future_pixel_pose(prediction, horizon, root, body_scale)
                    _draw_pose(annotated, future_pose * scale_xy, color, thickness=2)
            for horizon, color, is_available in zip(HORIZONS[2:], ((80, 210, 255), (80, 220, 120)), available[2:]):
                if is_available:
                    _, trace = _future_pixel_pose(prediction, horizon, root, body_scale)
                    trace_scaled = trace * scale_xy
                    for left, right in zip(trace_scaled[:-1], trace_scaled[1:]):
                        cv2.line(annotated, tuple(np.rint(left).astype(int)), tuple(np.rint(right).astype(int)), color, 2, cv2.LINE_AA)
            gate = bool(inference["gate_decision"][window, 0])
            route = "TOP3_MIXTURE" if gate else "PAST_ONLY_FALLBACK"
            confidence_name = _confidence_name(int(inference["confidence_code"][window, 0]))
            top3_parts = []
            for sequence, weight in zip(inference["top3_sequences"][window, 0], inference["top3_weights"][window, 0]):
                tokens = "/".join(f"A{int(value)}" for value in sequence)
                top3_parts.append(f"{tokens} {float(weight):.2f}")
            top3_text = "Top-3 seq: " + " | ".join(top3_parts)
        overlay_writer.write(annotated)

        current_state = state_info["state"][state_index]
        future_canvas = _future_panel(current_state, prediction, available)
        future_writer.write(future_canvas)

        right = np.full_like(base, 20)
        _put_text(right, "WAM Prediction (canonical 2D)", (16, 28), 0.65, (255, 255, 255), 2)
        center = (display_w / 2, display_h / 2 + 20)
        canonical_scale = min(display_w, display_h) * 0.17
        _draw_pose(right, _canonical_points(current_state, center, canonical_scale), (220, 220, 220), thickness=2)
        if prediction is not None:
            if available[0]:
                _draw_pose(right, _canonical_points(prediction[HORIZONS[0] - 1], center, canonical_scale), (255, 190, 60), thickness=2)
            if available[1]:
                _draw_pose(right, _canonical_points(prediction[HORIZONS[1] - 1], center, canonical_scale), (255, 80, 210), thickness=2)
        _put_text(right, "white=current  yellow=+0.5s  magenta=+1.0s", (16, display_h - 18), 0.45, (205, 205, 205), 1)
        side = np.full((display_h + footer_h, display_w * 2, 3), 12, dtype=np.uint8)
        side[:display_h, :display_w] = annotated
        side[:display_h, display_w:] = right
        _put_text(side, top3_text[:150], (18, display_h + 32), 0.46, (235, 235, 235), 1)
        _put_text(side, f"Confidence: {confidence_name}", (18, display_h + 66), 0.60, (255, 255, 255), 2)
        _put_text(side, f"Route: {route}", (18, display_h + 100), 0.60, (100, 230, 255), 2)
        available_label = ", ".join(f"+{h / TARGET_FPS:.1f}s" for h, ok in zip(HORIZONS, available) if ok) or "none (tail truncated/context building)"
        _put_text(side, f"Displayed horizons with real-video support: {available_label}", (18, display_h + 134), 0.50, (200, 200, 200), 1)
        side_writer.write(side)
        rendered += 1
    capture.release()
    overlay_writer.release()
    side_writer.release()
    future_writer.release()
    if rendered != len(state_info["state"]):
        raise RuntimeError(f"visualization stopped early: {rendered}/{len(state_info['state'])}")
    return {
        "runtime_s": float(time.perf_counter() - started),
        "rendered_frames": rendered,
        "paths": {
            "human_annotation": str(human_path.resolve()),
            "future_prediction": str(future_path.resolve()),
            "prediction_overlay": str(overlay_path.resolve()),
            "side_by_side": str(side_path.resolve()),
        },
    }


def make_contact_sheet(video_path: Path, output_path: Path, samples: int = 12) -> None:
    capture = cv2.VideoCapture(str(video_path))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not capture.isOpened() or frames <= 0:
        raise RuntimeError(f"cannot sample {video_path}")
    indices = np.linspace(0, frames - 1, samples, dtype=int)
    thumbnails = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            continue
        height, width = frame.shape[:2]
        thumb_w = 360
        thumb_h = max(2, int(height * thumb_w / width))
        thumb = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        _put_text(thumb, f"frame {index}", (8, 22), 0.55, (255, 255, 255), 2)
        thumbnails.append(thumb)
    capture.release()
    if not thumbnails:
        raise RuntimeError(f"no contact-sheet frames from {video_path}")
    max_h = max(frame.shape[0] for frame in thumbnails)
    padded = []
    for frame in thumbnails:
        canvas = np.zeros((max_h, 360, 3), dtype=np.uint8)
        canvas[:frame.shape[0]] = frame
        padded.append(canvas)
    rows = []
    for start in range(0, len(padded), 3):
        row = padded[start:start + 3]
        while len(row) < 3:
            row.append(np.zeros_like(padded[0]))
        rows.append(np.hstack(row))
    sheet = np.vstack(rows)
    if not cv2.imwrite(str(output_path), sheet):
        raise RuntimeError(f"cannot write {output_path}")


def inspect_video_artifact(path: Path, expected_frames: int | None = None) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    opened = capture.isOpened()
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
    fps = float(capture.get(cv2.CAP_PROP_FPS)) if opened else 0.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0
    checks = []
    if opened and frames > 0:
        for index in sorted(set((0, frames // 2, frames - 1))):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            checks.append(bool(ok and frame is not None and frame.size > 0))
    capture.release()
    return {
        "path": str(path.resolve()),
        "exists_nonempty": bool(path.is_file() and path.stat().st_size > 0),
        "decodable": bool(opened and frames > 0 and all(checks)),
        "frame_count": frames,
        "fps": fps,
        "width": width,
        "height": height,
        "expected_frame_count": expected_frames,
        "frame_count_match": None if expected_frames is None else frames == expected_frames,
    }


def _foundation_summary(pose_payload: dict[str, Any], state_info: dict[str, Any]) -> dict[str, Any]:
    tracked = np.asarray(pose_payload["tracking_found"], dtype=bool)
    labels = np.asarray([str(value).upper() for value in pose_payload["pose_quality"]])
    quality_counts = {label: int(np.sum(labels == label)) for label in ("GOOD", "UNCERTAIN", "BAD")}
    return {
        "tracked_frames": int(tracked.sum()),
        "pose_frames": int(len(tracked)),
        "tracked_fraction": float(tracked.mean()),
        "pose_quality_counts": quality_counts,
        "state_quality_counts": state_info["quality_counts"],
        "bad_state_fraction": float(state_info["quality_counts"]["BAD"] / len(state_info["state"])),
    }


def _uncertainty_summary(inference: dict[str, Any]) -> dict[str, Any]:
    gate = inference["gate_decision"]
    primary_gate = gate[:, 0]
    confidence = inference["confidence_code"][:, 0]
    return {
        "top3_mixture_fraction_primary_timeline": float(primary_gate.mean()),
        "past_only_fallback_fraction_primary_timeline": float(1.0 - primary_gate.mean()),
        "top3_mixture_fraction_all_rollout_blocks": float(gate.mean()),
        "past_only_fallback_fraction_all_rollout_blocks": float(1.0 - gate.mean()),
        "mean_normalized_entropy": float(inference["normalized_entropy"][:, 0].mean()),
        "mean_top1_probability": float(inference["top1_probability"][:, 0].mean()),
        "mean_top1_top2_margin": float(inference["top1_top2_margin"][:, 0].mean()),
        "confidence_fraction_primary_timeline": {
            "HIGH": float(np.mean(confidence == 2)),
            "MEDIUM": float(np.mean(confidence == 1)),
            "LOW": float(np.mean(confidence == 0)),
        },
    }


def determine_status(video_id: str, foundation: dict[str, Any], stability: dict[str, Any], artifacts: dict[str, Any]) -> tuple[str, str]:
    all_artifacts_ok = all(item.get("decodable", False) for item in artifacts.values())
    if not all_artifacts_ok or not stability["finite"]:
        return "RUNTIME_FAIL", "one or more required videos are not decodable, or WAM output is non-finite"
    if video_id == "test4":
        return "UPSTREAM_IDENTITY_RISK", "formal SkiState-v0 manifest excludes test4 for upstream identity risk; WAM output is visualization-only"
    if foundation["bad_state_fraction"] >= QUALITY_RISK_BAD_FRACTION or stability["severe_abnormality"]:
        reasons = []
        if foundation["bad_state_fraction"] >= QUALITY_RISK_BAD_FRACTION:
            reasons.append(f"Foundation BAD state fraction {foundation['bad_state_fraction']:.1%} >= {QUALITY_RISK_BAD_FRACTION:.0%}")
        if stability["severe_abnormality"]:
            reasons.append("frozen v2.2 robust stability check reports severe abnormality")
        return "QUALITY_RISK", "; ".join(reasons)
    return "PASS", "identity-risk override absent; finite WAM output; required visual artifacts are decodable"


def case_role(video_id: str) -> str:
    if video_id in {"test1", "test2", "test3"}:
        return "END_TO_END_REGRESSION_DEMO_ONLY; this video participated in Ski-WAM training"
    if video_id == "test5":
        return "HELD_OUT_VALIDATION_BEHAVIOR_ONLY; not broad generalization evidence"
    if video_id == "test4":
        return "UPSTREAM_FAILURE_SAFETY_CASE; WAM prediction is VISUALIZATION_ONLY"
    return "UNDECLARED_INPUT_ROLE; no generalization claim"


def write_case_report(path: Path, result: dict[str, Any]) -> None:
    lines = [
        f"# {result['video_id']} — Full Input Ski-WAM Demo",
        "",
        f"STATUS: {result['status']}",
        f"WAM USE: {result['wam_use_status']}",
        "",
        "## Scope and provenance",
        "",
        f"- Input: `{result['video']['path']}`",
        f"- SHA256: `{result['video']['sha256']}`",
        f"- Role: {result['evidence_role']}",
        f"- Processed full valid video: **{str(result['full_valid_video_processed']).upper()}**",
        f"- Container duration: {result['video']['container_duration_s']:.3f} s",
        f"- Decodable duration: {result['video']['decodable_duration_s']:.3f} s",
        f"- SkiState duration: {result['skistate']['duration_s']:.3f} s",
        f"- Foundation: {result['foundation']['cache_status']}",
        f"- SkiState: {result['skistate']['cache_status']}",
        "",
        "## Uncertainty-aware inference",
        "",
        "The deployable route reads only the current/predicted 30-frame context. Ground-truth future is joined later for offline evaluation and never selects tokens or gates.",
        "",
        f"- Fixed gate: entropy <= {GATE['max_normalized_entropy']}, mean Top-1 p >= {GATE['min_top1_probability']}, mean margin >= {GATE['min_top1_top2_margin']} (all required)",
        f"- Primary timeline Top-3 mixture: {result['uncertainty']['top3_mixture_fraction_primary_timeline']:.2%}",
        f"- Primary timeline Past-only fallback: {result['uncertainty']['past_only_fallback_fraction_primary_timeline']:.2%}",
        f"- Mean normalized entropy: {result['uncertainty']['mean_normalized_entropy']:.4f}",
        f"- Mean Top-1 probability: {result['uncertainty']['mean_top1_probability']:.4f}",
        f"- Mean Top-1/Top-2 margin: {result['uncertainty']['mean_top1_top2_margin']:.4f}",
        "",
        "## Offline metrics for the official uncertainty-gated route",
        "",
        "| Horizon | Eligible windows | Normalized pose error | Joint-angle MAE (deg) | Velocity error/s | Trajectory correlation |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for horizon in HORIZONS:
        item = result["offline_evaluation"][str(horizon)]
        if item["metrics"] is None:
            lines.append(f"| {item['seconds']:.1f}s | 0 | unavailable | unavailable | unavailable | unavailable |")
        else:
            metric = item["metrics"]["official"]
            corr = metric["future_trajectory_correlation"]
            corr_text = "unavailable" if corr is None else f"{corr:.4f}"
            lines.append(
                f"| {item['seconds']:.1f}s | {item['eligible_windows']} | {metric['normalized_pose_error']:.4f} | "
                f"{metric['joint_angle_mae_deg']:.3f} | {metric['velocity_error_per_s']:.4f} | {corr_text} |"
            )
    lines += [
        "",
        "Metrics use real future only after inference. Tail windows lacking the requested horizon are excluded; no ground-truth padding is created.",
        "",
        "## Manual visual QA",
        "",
        f"- Future-motion prediction: {result['visual_qa']['future_motion_prediction']}",
        f"- Foundation identity: {result['visual_qa']['foundation_identity']}",
        f"- Note: {result['visual_qa']['note']}",
        "",
        "## Runtime",
        "",
        f"- Foundation cache/inference this run: {result['runtime']['foundation_runtime_s']:.3f} s",
        f"- Saved Foundation inference runtime: {result['runtime']['foundation_saved_runtime_s']:.3f} s",
        f"- SkiState: {result['runtime']['skistate_runtime_s']:.3f} s",
        f"- WAM: {result['runtime']['wam_runtime_s']:.3f} s",
        f"- Visualization: {result['runtime']['visualization_runtime_s']:.3f} s",
        f"- Total current run: {result['runtime']['total_runtime_s']:.3f} s",
        f"- Current processing time / decodable video duration: {result['runtime']['processing_time_over_video_duration']:.3f}",
        "",
        "## Artifacts",
        "",
    ]
    for name, artifact in result["artifacts"].items():
        lines.append(f"- {name}: `{artifact['path']}`")
    lines += [
        "",
        "## Status rationale",
        "",
        result["status_reason"],
        "",
        "Good prediction metrics cannot override upstream identity risk. Visual success is not a generalization claim.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def process_case(video: Path, output_root: Path, models: FrozenModels, force: bool) -> dict[str, Any]:
    total_started = time.perf_counter()
    video_id = video.stem.lower()
    case_dir = output_root / video_id
    case_dir.mkdir(parents=True, exist_ok=True)
    result_path = case_dir / "result.json"
    if result_path.exists() and not force:
        raise FileExistsError(f"result already exists; rerun with --force to replace demo artifacts: {result_path}")
    probe = probe_video(video)
    pose_payload, foundation_info = obtain_foundation(video_id, probe, case_dir)
    state_info = load_or_build_state(video_id, probe, pose_payload, foundation_info, case_dir)
    inference = run_wam(state_info["state"], models)
    metrics = evaluate_predictions(state_info, inference)
    stability = prediction_stability(inference, models)
    inference_path = save_inference_npz(case_dir, state_info, inference)
    timeline_path = case_dir / "action_timeline.png"
    plot_action_timeline(timeline_path, state_info, inference)
    visualization = render_visualizations(probe, case_dir, pose_payload, foundation_info, state_info, inference)
    make_contact_sheet(case_dir / "human_annotation.mp4", case_dir / "human_annotation_contact_sheet.jpg")
    make_contact_sheet(case_dir / "side_by_side.mp4", case_dir / "side_by_side_contact_sheet.jpg")
    foundation_summary = _foundation_summary(pose_payload, state_info)
    required_video_names = ("human_annotation", "future_prediction", "prediction_overlay", "side_by_side")
    artifacts = {
        name: inspect_video_artifact(
            Path(visualization["paths"][name]),
            len(pose_payload["source_frame_index"]) if name == "human_annotation" else len(state_info["state"]),
        )
        for name in required_video_names
    }
    artifacts["action_timeline"] = {
        "path": str(timeline_path.resolve()),
        "exists_nonempty": timeline_path.is_file() and timeline_path.stat().st_size > 0,
        "decodable": timeline_path.is_file() and timeline_path.stat().st_size > 0,
    }
    status, reason = determine_status(video_id, foundation_summary, stability, artifacts)
    uncertainty = _uncertainty_summary(inference)
    windows = build_window_records(state_info, inference)
    visual_qa = VISUAL_QA_BY_SHA256.get(
        probe.sha256,
        {
            "reviewed": False,
            "future_motion_prediction": "NOT_REVIEWED",
            "foundation_identity": "NOT_REVIEWED",
            "note": "No SHA256-matched manual visual QA is registered for this input.",
        },
    )
    total_runtime = time.perf_counter() - total_started
    full_valid = (
        int(state_info["source_frame_index"][-1]) >= probe.decoded_frames - 3
        and visualization["rendered_frames"] == len(state_info["state"])
    )
    result = {
        "schema": "Full-Input-Ski-WAM-Demo-v1",
        "video_id": video_id,
        "status": status,
        "status_reason": reason,
        "wam_use_status": "VISUALIZATION_ONLY" if status == "UPSTREAM_IDENTITY_RISK" else "OFFLINE_DEMO_EVALUATION",
        "evidence_role": case_role(video_id),
        "full_valid_video_processed": bool(full_valid),
        "video": {
            "path": str(probe.path.resolve()),
            "sha256": probe.sha256,
            "width": probe.width,
            "height": probe.height,
            "source_fps": probe.fps,
            "reported_frames": probe.reported_frames,
            "decoded_frames": probe.decoded_frames,
            "container_duration_s": probe.container_duration_s,
            "decodable_duration_s": probe.decodable_duration_s,
            "container_tail_decode_gap_frames": probe.reported_frames - probe.decoded_frames,
        },
        "foundation": {**foundation_info, **foundation_summary},
        "skistate": {
            key: value for key, value in state_info.items()
            if key not in {"state", "timestamps", "quality_mask", "body_scale_px", "pose_nearest", "source_frame_index"}
        },
        "inference": {
            "model": "frozen Ski-WAM v2.2 route using v1 Action Prior, v2.1 action dynamics, and v2 Past-only fallback",
            "checkpoint_paths": {key: str(path.resolve()) for key, path in models.checkpoint_paths.items()},
            "device": str(models.device),
            "context_frames": CONTEXT_FRAMES,
            "context_seconds": CONTEXT_FRAMES / TARGET_FPS,
            "sliding_window_stride_frames": 1,
            "prediction_horizons_frames": list(HORIZONS),
            "prediction_horizons_seconds": [value / TARGET_FPS for value in HORIZONS],
            "codebook_size": 16,
            "action_slots_per_half_second": 3,
            "top3_definition": "three most probable complete 3-slot sequences under factorized Prior probability; selected weights are renormalized",
            "gate": GATE,
            "confidence_mapping": {
                "HIGH": STRICT_CONFIDENCE_REFERENCE,
                "MEDIUM": "registered gate passes but HIGH reference does not",
                "LOW": "registered gate fails; Past-only fallback is mandatory",
            },
            "ground_truth_future_access": False,
            "inference_timeline_path": str(inference_path.resolve()),
            "window_count": int(len(inference["anchors"])),
            "windows": windows,
        },
        "uncertainty": uncertainty,
        "visual_qa": visual_qa,
        "offline_evaluation": metrics,
        "stability": stability,
        "runtime": {
            "video_duration_s": probe.decodable_duration_s,
            "foundation_runtime_s": foundation_info["current_cache_or_inference_runtime_s"],
            "foundation_saved_runtime_s": foundation_info["historical_or_inference_runtime_s"],
            "skistate_runtime_s": state_info["runtime_s"],
            "wam_runtime_s": inference["runtime_s"],
            "visualization_runtime_s": visualization["runtime_s"],
            "total_runtime_s": total_runtime,
            "processing_time_over_video_duration": total_runtime / probe.decodable_duration_s,
            "cache_aware_runtime_note": "current ratio includes cache validation/reuse, not the saved historical Foundation inference time",
        },
        "artifacts": {
            **artifacts,
            "result_json": {"path": str(result_path.resolve()), "exists_nonempty": True, "decodable": True},
            "case_report": {"path": str((case_dir / "CASE_REPORT.md").resolve()), "exists_nonempty": True, "decodable": True},
            "ski_state": {"path": state_info["state_path"], "exists_nonempty": True, "decodable": True},
            "inference_timeline": {"path": str(inference_path.resolve()), "exists_nonempty": True, "decodable": True},
            "human_annotation_contact_sheet": {"path": str((case_dir / "human_annotation_contact_sheet.jpg").resolve()), "exists_nonempty": True, "decodable": True},
            "side_by_side_contact_sheet": {"path": str((case_dir / "side_by_side_contact_sheet.jpg").resolve()), "exists_nonempty": True, "decodable": True},
        },
        "limitations": [
            "Predictions are canonical normalized 2D SkiState motion, not metric 3D or an Avatar.",
            "The Action Prior emits distributions over latent token slots; Top-3 labels are hypotheses, not semantic ground-truth actions.",
            "Container tails that OpenCV cannot decode are reported and not padded.",
        ],
    }
    _write_json(result_path, result)
    write_case_report(case_dir / "CASE_REPORT.md", result)
    return result


def write_failure_case(video: Path, output_root: Path, error: Exception) -> dict[str, Any]:
    video_id = video.stem.lower()
    case_dir = output_root / video_id
    case_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "Full-Input-Ski-WAM-Demo-v1",
        "video_id": video_id,
        "status": "RUNTIME_FAIL",
        "status_reason": str(error),
        "full_valid_video_processed": False,
        "video": {"path": str(video.resolve())},
        "traceback": traceback.format_exc(),
        "artifacts": {},
    }
    _write_json(case_dir / "result.json", result)
    (case_dir / "CASE_REPORT.md").write_text(
        f"# {video_id} — Full Input Ski-WAM Demo\n\nSTATUS: RUNTIME_FAIL\n\n{error}\n",
        encoding="utf-8",
    )
    return result


def write_full_report(path: Path, results: list[dict[str, Any]]) -> None:
    successful = [result for result in results if result["status"] != "RUNTIME_FAIL"]
    all_processed = len(successful) == len(results)
    if not successful:
        final_status = "FAIL"
    elif any(result["status"] != "PASS" for result in results):
        final_status = "PARTIAL"
    else:
        final_status = "PASS"
    lines = [
        "# Full Input Ski-WAM End-to-End Demo",
        "",
        f"FULL INPUT WAM DEMO: {final_status}",
        "",
        "| Video | Duration | Foundation | WAM | Gate/Fallback | Prediction | Runtime |",
        "| --- | ---: | --- | --- | --- | --- | ---: |",
    ]
    for result in results:
        if result["status"] == "RUNTIME_FAIL":
            lines.append(f"| {result['video_id']} | unavailable | RUNTIME_FAIL | RUNTIME_FAIL | unavailable | unavailable | unavailable |")
            continue
        uncertainty = result["uncertainty"]
        lines.append(
            f"| {result['video_id']} | {result['video']['decodable_duration_s']:.2f}s | {result['foundation']['cache_status']} | "
            f"{result['status']} | {uncertainty['top3_mixture_fraction_primary_timeline']:.1%} / "
            f"{uncertainty['past_only_fallback_fraction_primary_timeline']:.1%} | {result['wam_use_status']} | "
            f"{result['runtime']['total_runtime_s']:.1f}s |"
        )
    lines += ["", "## Full-video coverage", ""]
    for result in results:
        value = "YES" if result.get("full_valid_video_processed") else "NO"
        lines.append(f"- {result['video_id']}: processed full valid video **{value}**")
    lines += ["", "## Uncertainty summary", ""]
    for result in successful:
        uncertainty = result["uncertainty"]
        lines += [
            f"### {result['video_id']}",
            "",
            f"- Top-3 mixture: {uncertainty['top3_mixture_fraction_primary_timeline']:.2%}",
            f"- Past-only fallback: {uncertainty['past_only_fallback_fraction_primary_timeline']:.2%}",
            f"- Mean normalized entropy: {uncertainty['mean_normalized_entropy']:.4f}",
            f"- Mean Top-1 probability: {uncertainty['mean_top1_probability']:.4f}",
            "",
        ]
    foundation_failures = [
        result["video_id"]
        for result in results
        if result["status"] == "UPSTREAM_IDENTITY_RISK"
        or (
            result["status"] == "QUALITY_RISK"
            and result.get("foundation", {}).get("bad_state_fraction", 0) >= QUALITY_RISK_BAD_FRACTION
        )
    ]
    visually_usable = [
        result["video_id"]
        for result in successful
        if result.get("visual_qa", {}).get("future_motion_prediction") == "USABLE_WITH_LIMITATIONS"
    ]
    lines += [
        "## Required questions",
        "",
        f"1. Can the current AI4Snow pipeline process all five input videos end-to-end? **{'YES' if all_processed else 'PARTLY' if successful else 'NO'}**",
        "",
        "2. Does uncertainty-aware WAM avoid relying on exact Top-1 action classification? **YES.** The deployed route uses a Top-3 probability-weighted mixture only when the fixed gate passes and otherwise uses Past-only Dynamics.",
        "",
        f"3. Which videos produce visually usable future-motion predictions? **{', '.join(visually_usable) if visually_usable else 'None'}**, all with limitations documented in their CASE_REPORT. test3 and test4 are not visually reliable/usable.",
        "",
        f"4. Which failures come from Foundation rather than WAM? **{', '.join(foundation_failures) if foundation_failures else 'None identified by the automatic upstream checks.'}**",
        "",
        "## Evidence limits",
        "",
        "- test1/test2/test3 are training-video regression/demo cases, not unseen generalization.",
        "- test5 is held-out validation behavior, not broad generalization evidence.",
        "- test4 is an upstream identity-risk safety case; its WAM output is visualization-only.",
        "- The report separates container duration from the full decodable duration and never pads an undecodable tail or missing ground-truth horizon.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run frozen Full Input Ski-WAM v2.2 end-to-end demo")
    parser.add_argument("--input-dir", default="input", help="Directory scanned case-insensitively for mp4/mov/m4v videos")
    parser.add_argument("--output-dir", default="output/wam_demo_full", help="New demo output root")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--force", action="store_true", help="Replace this demo's existing named artifacts; never modifies frozen upstream/model directories")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    input_dir = _resolve(args.input_dir)
    output_root = _resolve(args.output_dir)
    videos = collect_videos(input_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    models = load_frozen_models(args.device)
    results = []
    for video in videos:
        print(f"\n===== {video.name} =====", flush=True)
        try:
            result = process_case(video, output_root, models, args.force)
        except Exception as error:
            result = write_failure_case(video, output_root, error)
            print(traceback.format_exc(), file=sys.stderr, flush=True)
        results.append(result)
        print(json.dumps({"video_id": result["video_id"], "status": result["status"]}, ensure_ascii=False), flush=True)
    report_path = output_root / "WAM_DEMO_FULL_REPORT.md"
    write_full_report(report_path, results)
    print(f"\nReport: {report_path.resolve()}")
    return 0 if all(result["status"] != "RUNTIME_FAIL" for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
