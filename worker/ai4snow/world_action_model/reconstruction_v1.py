#!/usr/bin/env python3
"""True same-time reconstruction for the three test1 selected motion ranges.

The frozen Ski-WAM v1 posterior VQ path is reused exactly as trained:
30 real context frames + the same 15-frame target block are encoded into three
quantized latent action slots, and ChunkTransitionDecoder reconstructs that
target block.  Each 30-frame selected segment is reconstructed as two
teacher-forced blocks.  No smoothing or future-predicted action is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


WAM_ROOT = Path(__file__).resolve().parent
AI4SNOW_ROOT = WAM_ROOT.parent
V1_DIR = WAM_ROOT / "v1"
sys.path[:0] = [str(V1_DIR), str(WAM_ROOT), str(AI4SNOW_ROOT)]

if __package__ in {None, ""}:
    sys.path.insert(0, str(AI4SNOW_ROOT))
    from world_action_model.adapter import HumanMotionSequence, build_human_motion_sequence
    from world_action_model.integration_v1 import (
        FPS,
        VIDEO_ID,
        _draw_pose,
        _put_centered,
        _writer,
        inspect_video,
        recompute_formal_selection,
    )
    from world_action_model.state_builder import SourceSpec
else:
    from .adapter import HumanMotionSequence, build_human_motion_sequence
    from .integration_v1 import (
        FPS,
        VIDEO_ID,
        _draw_pose,
        _put_centered,
        _writer,
        inspect_video,
        recompute_formal_selection,
    )
    from .state_builder import SourceSpec

from evaluate_v1 import load_models as load_v1_models  # noqa: E402
from models_v1 import quantize_chunks  # noqa: E402


STATE_DIM = 131
CONTEXT_FRAMES = 30
BLOCK_FRAMES = 15
BLOCKS_PER_SEGMENT = 2
SEGMENT_FRAMES = BLOCK_FRAMES * BLOCKS_PER_SEGMENT


@dataclass(frozen=True)
class FrozenReconstructor:
    device: torch.device
    encoder: torch.nn.Module
    quantizer: torch.nn.Module
    decoder: torch.nn.Module
    mean: np.ndarray
    std: np.ndarray
    checkpoint_path: Path
    checkpoint_sha256: str
    train_videos: tuple[str, ...]
    validation_videos: tuple[str, ...]


@dataclass(frozen=True)
class ReconstructionWindows:
    past: np.ndarray
    target: np.ndarray
    quality: np.ndarray
    segment_ids: np.ndarray
    block_ids: np.ndarray
    context_frame_starts: np.ndarray
    target_frame_indices: np.ndarray

    def validate(self) -> None:
        blocks = len(self.past)
        if self.past.shape != (blocks, CONTEXT_FRAMES, STATE_DIM):
            raise ValueError(f"invalid past shape: {self.past.shape}")
        if self.target.shape != (blocks, BLOCK_FRAMES, STATE_DIM):
            raise ValueError(f"invalid target shape: {self.target.shape}")
        if self.quality.shape != (blocks, BLOCK_FRAMES):
            raise ValueError(f"invalid quality shape: {self.quality.shape}")
        if self.target_frame_indices.shape != (blocks, BLOCK_FRAMES):
            raise ValueError(f"invalid target index shape: {self.target_frame_indices.shape}")
        if not np.isfinite(self.past).all() or not np.isfinite(self.target).all():
            raise ValueError("reconstruction windows contain NaN/Inf")
        if any(len(value) != blocks for value in (self.segment_ids, self.block_ids, self.context_frame_starts)):
            raise ValueError("reconstruction window metadata is not aligned")


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, Path):
        return str(value.resolve())
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_reconstructor(device_name: str) -> FrozenReconstructor:
    device = torch.device(
        "mps" if device_name == "auto" and torch.backends.mps.is_available()
        else ("cpu" if device_name == "auto" else device_name)
    )
    checkpoint_path = WAM_ROOT / "output" / "v1" / "model" / "ski_wam_v1.pt"
    checkpoint, models = load_v1_models(checkpoint_path, device)
    required = ("encoder", "quantizer", "transition_decoder")
    if any(name not in models for name in required):
        raise ValueError(f"checkpoint has no complete reconstruction path: {required}")
    if int(checkpoint["context_frames"]) != CONTEXT_FRAMES or int(checkpoint["future_frames"]) != BLOCK_FRAMES:
        raise ValueError("checkpoint context/future contract does not match reconstruction v1")
    if list(checkpoint["chunk_layout"]) != [6, 6, 3]:
        raise ValueError(f"unexpected latent action layout: {checkpoint['chunk_layout']}")
    mean = checkpoint["mean"].cpu().numpy().astype(np.float32)
    std = checkpoint["std"].cpu().numpy().astype(np.float32)
    if mean.shape != (STATE_DIM,) or std.shape != (STATE_DIM,) or np.any(std <= 0):
        raise ValueError("invalid SkiState-v0 normalization in reconstruction checkpoint")
    return FrozenReconstructor(
        device=device,
        encoder=models["encoder"],
        quantizer=models["quantizer"],
        decoder=models["transition_decoder"],
        mean=mean,
        std=std,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=_sha256(checkpoint_path),
        train_videos=tuple(checkpoint["train_videos"]),
        validation_videos=tuple(checkpoint["validation_videos"]),
    )


def prepare_reconstruction_windows(
    sequence: HumanMotionSequence,
    full_states: np.ndarray,
    full_quality: np.ndarray,
) -> ReconstructionWindows:
    """Map the selected HumanMotionSequence to exact same-time WAM blocks."""
    states = np.asarray(full_states, dtype=np.float32)
    quality = np.asarray(full_quality, dtype=np.int8)
    if states.ndim != 2 or states.shape[1] != STATE_DIM or len(quality) != len(states):
        raise ValueError("full SkiState-v0 cache is invalid")
    past_rows, target_rows, quality_rows = [], [], []
    segment_rows, block_rows, context_starts, target_indices = [], [], [], []
    for selected in sequence.selected_ranges:
        sequence_indices = np.flatnonzero(sequence.segment_ids == selected.segment_id)
        if len(sequence_indices) != SEGMENT_FRAMES:
            raise ValueError(f"segment {selected.segment_id} must contain {SEGMENT_FRAMES} frames")
        selected_states = sequence.states[sequence_indices]
        selected_quality = sequence.quality_mask[sequence_indices]
        full_selection = states[selected.state_frame_start:selected.state_frame_end_exclusive]
        np.testing.assert_allclose(selected_states, full_selection, rtol=0, atol=2e-5)
        np.testing.assert_array_equal(selected_quality, quality[selected.state_frame_start:selected.state_frame_end_exclusive])
        for block_id in range(BLOCKS_PER_SEGMENT):
            local_start = block_id * BLOCK_FRAMES
            target_start = selected.state_frame_start + local_start
            context_start = target_start - CONTEXT_FRAMES
            target_stop = target_start + BLOCK_FRAMES
            if context_start < 0 or target_stop > len(states):
                raise ValueError(f"no complete WAM context/target for segment {selected.segment_id}, block {block_id}")
            past_rows.append(states[context_start:target_start])
            target_rows.append(selected_states[local_start:local_start + BLOCK_FRAMES])
            quality_rows.append(selected_quality[local_start:local_start + BLOCK_FRAMES])
            segment_rows.append(selected.segment_id)
            block_rows.append(block_id)
            context_starts.append(context_start)
            target_indices.append(np.arange(target_start, target_stop, dtype=np.int64))
    result = ReconstructionWindows(
        past=np.stack(past_rows).astype(np.float32),
        target=np.stack(target_rows).astype(np.float32),
        quality=np.stack(quality_rows).astype(np.int8),
        segment_ids=np.asarray(segment_rows, dtype=np.int64),
        block_ids=np.asarray(block_rows, dtype=np.int64),
        context_frame_starts=np.asarray(context_starts, dtype=np.int64),
        target_frame_indices=np.stack(target_indices),
    )
    result.validate()
    return result


@torch.no_grad()
def reconstruct_blocks(windows: ReconstructionWindows, models: FrozenReconstructor) -> dict[str, np.ndarray]:
    """Posterior VQ reconstruction; the target is deliberately an encoder input."""
    windows.validate()
    past = torch.from_numpy(((windows.past - models.mean) / models.std).astype(np.float32)).to(models.device)
    target = torch.from_numpy(((windows.target - models.mean) / models.std).astype(np.float32)).to(models.device)
    posterior_latent, past_summary, motion_signature = models.encoder(past, target)
    quantized = quantize_chunks(models.quantizer, posterior_latent)
    reconstruction_normalized = models.decoder(past_summary, quantized["quantized"])
    reconstruction = reconstruction_normalized.cpu().numpy() * models.std + models.mean
    result = {
        "reconstructed_blocks": reconstruction.astype(np.float32),
        "posterior_latent": posterior_latent.cpu().numpy().astype(np.float32),
        "quantized_latent": quantized["quantized"].cpu().numpy().astype(np.float32),
        "posterior_tokens": quantized["indices"].cpu().numpy().astype(np.int64),
        "posterior_distances": quantized["distances"].cpu().numpy().astype(np.float32),
        "motion_signature": motion_signature.cpu().numpy().astype(np.float32),
    }
    if result["reconstructed_blocks"].shape != windows.target.shape:
        raise RuntimeError(f"decoder returned wrong shape: {result['reconstructed_blocks'].shape}")
    if not all(np.isfinite(value).all() for value in result.values()):
        raise RuntimeError("posterior reconstruction contains NaN/Inf")
    return result


def assemble_reconstructed_segments(blocks: np.ndarray, segment_ids: np.ndarray, block_ids: np.ndarray) -> np.ndarray:
    blocks = np.asarray(blocks, dtype=np.float32)
    segments = []
    for segment_id in np.unique(segment_ids):
        indices = np.flatnonzero(segment_ids == segment_id)
        indices = indices[np.argsort(block_ids[indices])]
        if len(indices) != BLOCKS_PER_SEGMENT or block_ids[indices].tolist() != [0, 1]:
            raise ValueError(f"incomplete reconstruction blocks for segment {segment_id}")
        segments.append(np.concatenate([blocks[index] for index in indices], axis=0))
    result = np.stack(segments).astype(np.float32)
    if result.shape[1:] != (SEGMENT_FRAMES, STATE_DIM):
        raise ValueError(f"assembled reconstruction has wrong shape: {result.shape}")
    return result


def _motion_stats(states: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    pose = states[..., :34].reshape(len(states), SEGMENT_FRAMES, 17, 2)
    velocity = np.diff(pose, axis=1) * FPS
    velocity_valid = valid[:, 1:] & valid[:, :-1]
    acceleration = np.diff(velocity, axis=1) * FPS
    acceleration_valid = velocity_valid[:, 1:] & velocity_valid[:, :-1]

    def summarize(values: np.ndarray, mask: np.ndarray) -> dict[str, float | None]:
        magnitude = np.linalg.norm(values, axis=-1).mean(axis=-1)
        selected = magnitude[mask]
        if not len(selected):
            return {"mean": None, "p95": None, "max": None}
        return {
            "mean": float(selected.mean()),
            "p95": float(np.percentile(selected, 95)),
            "max": float(selected.max()),
        }

    seam_jump = np.linalg.norm(pose[:, BLOCK_FRAMES] - pose[:, BLOCK_FRAMES - 1], axis=-1).mean(axis=-1)
    return {
        "pose_velocity_magnitude_per_s": summarize(velocity, velocity_valid),
        "pose_acceleration_magnitude_per_s2": summarize(acceleration, acceleration_valid),
        "decoder_block_seam_pose_jump": {
            "per_segment": seam_jump.tolist(),
            "mean": float(seam_jump.mean()),
            "max": float(seam_jump.max()),
        },
        "cross_segment_transitions_included": False,
        "post_smoothing_applied": False,
    }


def reconstruction_metrics(
    reconstructed: np.ndarray,
    ground_truth: np.ndarray,
    valid: np.ndarray,
) -> dict[str, Any]:
    if reconstructed.shape != ground_truth.shape or reconstructed.shape[1:] != (SEGMENT_FRAMES, STATE_DIM):
        raise ValueError("reconstruction/ground-truth shape mismatch")
    if valid.shape != reconstructed.shape[:2]:
        raise ValueError("valid mask is not aligned")
    difference = reconstructed - ground_truth
    pose_difference = difference[..., :34].reshape(len(reconstructed), SEGMENT_FRAMES, 17, 2)
    pose_error = np.linalg.norm(pose_difference, axis=-1)
    gt_pose = ground_truth[..., :34].reshape(len(ground_truth), SEGMENT_FRAMES, 17, 2)
    reconstruction_pose = reconstructed[..., :34].reshape(len(reconstructed), SEGMENT_FRAMES, 17, 2)
    gt_velocity = np.diff(gt_pose, axis=1) * FPS
    reconstruction_velocity = np.diff(reconstruction_pose, axis=1) * FPS
    velocity_valid = valid[:, 1:] & valid[:, :-1]
    velocity_error = np.linalg.norm(reconstruction_velocity - gt_velocity, axis=-1).mean(axis=-1)
    return {
        "valid_frames": int(valid.sum()),
        "state_mse": float(np.square(difference[valid]).mean()),
        "normalized_pose_mean_joint_l2": float(pose_error[valid].mean()),
        "pose_velocity_error_per_s": float(velocity_error[velocity_valid].mean()),
        "ground_truth_temporal_sanity": _motion_stats(ground_truth, valid),
        "reconstruction_temporal_sanity": _motion_stats(reconstructed, valid),
        "role": "test1 same-time reconstruction sanity only; no benchmark threshold",
    }


def render_reconstruction(
    sequence: HumanMotionSequence,
    reconstructed_segments: np.ndarray,
    output_path: Path,
) -> tuple[dict[str, Any], Path]:
    size = (1280, 720)
    writer = _writer(output_path, size)
    frame_count = 0
    contact_frames: list[np.ndarray] = []
    for segment_index, selected in enumerate(sequence.selected_ranges):
        if segment_index:
            for _ in range(15):
                slate = np.full((size[1], size[0], 3), 18, dtype=np.uint8)
                _put_centered(slate, f"SEGMENT {selected.segment_id + 1}", 330, 0.9, (80, 210, 255))
                _put_centered(slate, f"{selected.start_sec:.2f}-{selected.end_sec:.2f} s | DISCONTINUOUS RANGE", 380, 0.62, (220, 220, 220))
                writer.write(slate); frame_count += 1
        indices = np.flatnonzero(sequence.segment_ids == selected.segment_id)
        for local, index in enumerate(indices):
            frame = np.full((size[1], size[0], 3), 25, dtype=np.uint8)
            cv2.line(frame, (640, 100), (640, 650), (85, 85, 85), 2)
            _put_centered(frame, f"Segment {selected.segment_id + 1} | {selected.start_sec:.2f}-{selected.end_sec:.2f} s | SAME TIME", 48, 0.66, (235, 235, 235))
            cv2.putText(frame, "GROUND TRUTH / REAL", (180, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 220, 120), 2, cv2.LINE_AA)
            cv2.putText(frame, "WAM RECONSTRUCTION", (815, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 210, 255), 2, cv2.LINE_AA)
            _draw_pose(frame, sequence.states[index], (320, 380), (90, 220, 120))
            _draw_pose(frame, reconstructed_segments[segment_index, local], (960, 380), (80, 210, 255))
            _put_centered(frame, f"frame {local + 1}/{SEGMENT_FRAMES} | global t={sequence.timestamps[index]:.3f}s", 685, 0.57, (210, 210, 210))
            writer.write(frame); frame_count += 1
            if local in (0, 14, 29):
                contact_frames.append(frame.copy())
    writer.release()
    contact_path = output_path.with_name("real_vs_wam_reconstruction_contact_sheet.jpg")
    thumbnails = [cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA) for frame in contact_frames]
    sheet = np.vstack([np.hstack(thumbnails[row:row + 3]) for row in range(0, len(thumbnails), 3)])
    if not cv2.imwrite(str(contact_path), sheet):
        raise RuntimeError(f"failed to write {contact_path}")
    return inspect_video(output_path, expected_frames=frame_count), contact_path


def _report(summary: dict[str, Any]) -> str:
    metric = summary["metrics"]
    temporal = metric["reconstruction_temporal_sanity"]
    lines = [
        "# WORLD ACTION MODEL RECONSTRUCTION v1",
        "",
        "## Input",
        "",
        "- video: test1",
        "- selected ranges: " + ", ".join(
            f"{item['start_sec']:.2f}-{item['end_sec']:.2f}s" for item in summary["selected_ranges"]
        ),
        "- segments / frames / fps: 3 / 90 / 30.0",
        "",
        "## Reconstruction Method",
        "",
        "- Reconstruction Method: frozen Ski-WAM v1 posterior VQ encoder-decoder reconstruction.",
        "- Encoder: ChunkTransitionEncoder reads a real 30-frame context plus the same 15-frame target transition.",
        "- Latent representation: three ordered 16D posterior vectors quantized to three K=16 latent-action tokens (6+6+3 frames).",
        "- Decoder: ChunkTransitionDecoder reconstructs the same normalized 15-frame target block; two blocks reconstruct each 30-frame segment.",
        "- teacher forcing: YES; every block uses the real preceding 30-frame state context.",
        "- ground-truth future used: YES, only as the posterior encoder target for reconstruction.",
        "- free-running: NO.",
        "- posterior latent action used: YES.",
        "- predicted latent action used: NO.",
        "- smoothing/interpolation/EMA: NONE.",
        "",
        "## Result",
        "",
        f"- reconstructed_states: {summary['reconstruction']['reconstructed_states_shape']}",
        f"- state MSE: {metric['state_mse']:.6f}",
        f"- normalized pose mean joint L2: {metric['normalized_pose_mean_joint_l2']:.6f}",
        f"- pose velocity error / s: {metric['pose_velocity_error_per_s']:.6f}",
        f"- reconstruction velocity magnitude mean / p95: {temporal['pose_velocity_magnitude_per_s']['mean']:.6f} / {temporal['pose_velocity_magnitude_per_s']['p95']:.6f}",
        f"- reconstruction acceleration magnitude mean / p95: {temporal['pose_acceleration_magnitude_per_s2']['mean']:.6f} / {temporal['pose_acceleration_magnitude_per_s2']['p95']:.6f}",
        f"- 15-frame decoder seam jump mean: {temporal['decoder_block_seam_pose_jump']['mean']:.6f}",
        "- segment boundaries: preserved; cross-segment differences excluded.",
        "- evidence scope: test1 is in the frozen checkpoint training split; this is integration/reconstruction evidence, not generalization evidence.",
        "",
        "## Status",
        "",
        "- Foundation -> Motion Selection: PASS",
        "- selected HumanMotionSequence -> posterior encoder: PASS",
        "- posterior latent -> decoder reconstruction: PASS",
        "- finite/shape/time alignment: PASS",
        "- visualization decode: PASS",
        "- visual quality: QUALITY_RISK; motion is trackable, but coarse/anatomically distorted frames and decoder-block temporal discontinuity remain.",
        "",
        "Overall: WORLD ACTION MODEL RECONSTRUCTION v1: PASS",
        "",
    ]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
        raise FileExistsError(f"{output_dir} is not empty; pass --force to replace reconstruction-v1 files")
    output_dir.mkdir(parents=True, exist_ok=True)

    selection, cache, selection_provenance = recompute_formal_selection()
    demo = cache["demo"]
    source = SourceSpec(
        video_id=VIDEO_ID,
        video_path=Path(demo["video"]["path"]).resolve(),
        pose_path=Path(demo["foundation"]["pose_sequence_path"]).resolve(),
        profile_path=Path(demo["foundation"]["profile_path"]).resolve(),
    )
    sequence = build_human_motion_sequence(source, selection, target_fps=FPS)
    full_states = np.asarray(cache["state"]["states"], dtype=np.float32)
    full_quality = np.asarray(cache["state"]["quality_mask"], dtype=np.int8)
    windows = prepare_reconstruction_windows(sequence, full_states, full_quality)
    models = load_frozen_reconstructor(args.device)
    model_start = time.perf_counter()
    block_result = reconstruct_blocks(windows, models)
    model_runtime = time.perf_counter() - model_start
    reconstructed_segments = assemble_reconstructed_segments(
        block_result["reconstructed_blocks"], windows.segment_ids, windows.block_ids
    )
    ground_truth_segments = np.stack([
        sequence.states[sequence.segment_ids == selected.segment_id]
        for selected in sequence.selected_ranges
    ]).astype(np.float32)
    valid_segments = np.stack([
        sequence.valid_mask[sequence.segment_ids == selected.segment_id]
        for selected in sequence.selected_ranges
    ]).astype(bool)
    reconstructed_states = reconstructed_segments.reshape(-1, STATE_DIM)
    if reconstructed_states.shape != sequence.states.shape:
        raise RuntimeError("flat reconstruction does not align with HumanMotionSequence")
    if not np.array_equal(sequence.timestamps, np.concatenate([
        sequence.timestamps[sequence.segment_ids == selected.segment_id]
        for selected in sequence.selected_ranges
    ])):
        raise RuntimeError("timestamp order changed during reconstruction")
    metrics = reconstruction_metrics(reconstructed_segments, ground_truth_segments, valid_segments)

    result_pt_path = output_dir / "reconstruction_result.pt"
    torch.save({
        "schema": "Ski-WAM-Reconstruction-v1",
        "video_id": VIDEO_ID,
        "reconstructed_states": torch.from_numpy(reconstructed_states.copy()),
        "reconstructed_segments": torch.from_numpy(reconstructed_segments.copy()),
        "ground_truth_states": torch.from_numpy(sequence.states.copy()),
        "ground_truth_segments": torch.from_numpy(ground_truth_segments.copy()),
        "timestamps": torch.from_numpy(sequence.timestamps.copy()),
        "valid_mask": torch.from_numpy(sequence.valid_mask.copy()),
        "segment_ids": torch.from_numpy(sequence.segment_ids.copy()),
        "selected_ranges": [item.to_dict() for item in sequence.selected_ranges],
        "past_context_blocks": torch.from_numpy(windows.past.copy()),
        "target_blocks": torch.from_numpy(windows.target.copy()),
        "target_frame_indices": torch.from_numpy(windows.target_frame_indices.copy()),
        "context_frame_starts": torch.from_numpy(windows.context_frame_starts.copy()),
        "block_segment_ids": torch.from_numpy(windows.segment_ids.copy()),
        "block_ids": torch.from_numpy(windows.block_ids.copy()),
        **{name: torch.from_numpy(value.copy()) for name, value in block_result.items()},
        "metadata": {
            "reconstruction_method": "frozen Ski-WAM v1 posterior VQ encoder-decoder reconstruction",
            "teacher_forcing": True,
            "ground_truth_future_used": True,
            "ground_truth_future_role": "posterior encoder target for same-time reconstruction",
            "free_running": False,
            "posterior_latent_action_used": True,
            "predicted_latent_action_used": False,
            "post_smoothing_applied": False,
            "checkpoint_path": str(models.checkpoint_path.resolve()),
            "checkpoint_sha256": models.checkpoint_sha256,
            "segment_boundary_rule": "each segment reconstructed independently; no cross-segment transition",
        },
    }, result_pt_path)

    video_path = output_dir / "real_vs_wam_reconstruction.mp4"
    video_check, contact_sheet_path = render_reconstruction(sequence, reconstructed_segments, video_path)
    visualization_pass = bool(
        video_check["exists_nonempty"]
        and video_check["decodable"]
        and video_check["expected_frame_match"]
        and contact_sheet_path.is_file()
        and contact_sheet_path.stat().st_size > 0
    )
    if not visualization_pass:
        raise RuntimeError("reconstruction visualization validation failed")

    selected_ranges = [item.to_dict() for item in sequence.selected_ranges]
    summary = {
        "schema": "Ski-WAM-Reconstruction-v1-summary",
        "status": "WORLD ACTION MODEL RECONSTRUCTION v1: PASS",
        "video_id": VIDEO_ID,
        "pipeline": "test1 -> Foundation -> Motion Selection -> HumanMotionSequence -> posterior encoder -> VQ latent action -> transition decoder -> reconstructed states -> real_vs_wam_reconstruction.mp4",
        "selection": selection_provenance,
        "selected_ranges": selected_ranges,
        "reconstruction": {
            "method": "frozen Ski-WAM v1 posterior VQ encoder-decoder reconstruction",
            "encoder": "ChunkTransitionEncoder",
            "latent_representation": "3 ordered quantized 16D posterior latent action vectors; K=16 token codebook; 6+6+3-frame layout",
            "decoder": "ChunkTransitionDecoder",
            "teacher_forcing": True,
            "ground_truth_future_used": True,
            "ground_truth_future_role": "posterior encoder target for reconstruction of the same 15 frames",
            "free_running": False,
            "posterior_latent_action_used": True,
            "predicted_latent_action_used": False,
            "post_smoothing_applied": False,
            "segments": len(sequence.selected_ranges),
            "frames": len(sequence.states),
            "fps": sequence.fps,
            "state_dim": STATE_DIM,
            "reconstructed_states_shape": list(reconstructed_states.shape),
            "reconstructed_segments_shape": list(reconstructed_segments.shape),
            "checkpoint_path": str(models.checkpoint_path.resolve()),
            "checkpoint_sha256": models.checkpoint_sha256,
            "train_videos": list(models.train_videos),
            "validation_videos": list(models.validation_videos),
        },
        "posterior_tokens": block_result["posterior_tokens"].reshape(len(sequence.selected_ranges), BLOCKS_PER_SEGMENT, 3),
        "metrics": metrics,
        "alignment": {
            "same_time": True,
            "same_frame_count": True,
            "same_fps": True,
            "same_segment_ids": True,
            "global_timestamps_preserved": True,
            "cross_segment_transitions_included": False,
            "target_frame_indices": windows.target_frame_indices,
        },
        "visualization": {
            "status": "PASS",
            "video": video_check,
            "contact_sheet": str(contact_sheet_path.resolve()),
            "fixed_viewport_for_both_sides": True,
            "visual_quality": "QUALITY_RISK",
            "visual_quality_note": "Motion is trackable, but coarse/anatomically distorted poses and a decoder-block seam remain visible; no smoothing was applied.",
        },
        "scope_guards": {
            "test1_only": True,
            "foundation_inference_called": False,
            "selector_modified": False,
            "casi_called": False,
            "new_training_run": False,
            "future_prediction_code_modified": False,
        },
        "runtime": {
            "reconstruction_model_s": model_runtime,
            "total_s": float(time.perf_counter() - started),
            "device": str(models.device),
        },
        "artifacts": {
            "reconstruction_result_pt": str(result_pt_path.resolve()),
            "reconstruction_result_json": str((output_dir / "reconstruction_result.json").resolve()),
            "real_vs_wam_reconstruction_mp4": str(video_path.resolve()),
            "contact_sheet": str(contact_sheet_path.resolve()),
            "report": str((output_dir / "WORLD_ACTION_MODEL_RECONSTRUCTION_V1_REPORT.md").resolve()),
        },
    }
    _write_json(output_dir / "reconstruction_result.json", summary)
    (output_dir / "WORLD_ACTION_MODEL_RECONSTRUCTION_V1_REPORT.md").write_text(_report(summary), encoding="utf-8")
    print(json.dumps(_json_ready({
        "status": summary["status"],
        "selected_ranges": selected_ranges,
        "reconstruction": summary["reconstruction"],
        "posterior_tokens": summary["posterior_tokens"],
        "metrics": metrics,
        "visualization": summary["visualization"],
        "output_dir": output_dir,
    }), indent=2, ensure_ascii=False))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run test1 World Action Model Reconstruction v1")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=AI4SNOW_ROOT / "output" / "world_action_model_reconstruction_v1" / VIDEO_ID,
    )
    parser.add_argument("--device", default="cpu", choices=("auto", "cpu", "mps"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
