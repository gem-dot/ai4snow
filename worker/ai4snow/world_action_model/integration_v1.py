#!/usr/bin/env python3
"""Run the test1 Foundation -> Motion Selection -> WAM integration.

This entry point is intentionally narrow: it consumes saved Foundation/WAM
caches, reruns the frozen selector, adapts only the selected PoseSequence
ranges, and performs one 15-frame uncertainty-aware future prediction per
selected segment.  It never calls Foundation inference or CASI.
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
V2_DIR = WAM_ROOT / "v2"
V21_DIR = WAM_ROOT / "v2_1"
V22_DIR = WAM_ROOT / "v2_2"
sys.path[:0] = [str(V22_DIR), str(V21_DIR), str(V2_DIR), str(V1_DIR), str(WAM_ROOT), str(AI4SNOW_ROOT)]

if __package__ in {None, ""}:
    sys.path.insert(0, str(AI4SNOW_ROOT))
    from world_action_model.adapter import HumanMotionSequence, build_human_motion_sequence
    from world_action_model.state_builder import FEATURE_NAMES, SourceSpec
else:
    from .adapter import HumanMotionSequence, build_human_motion_sequence
    from .state_builder import FEATURE_NAMES, SourceSpec

from evaluate_v1 import load_models as load_v1_models  # noqa: E402
from models_v1 import ChunkActionConditionedDynamics  # noqa: E402
from models_v2 import PastOnlyDynamics  # noqa: E402
from rollout import joint_topk_action_sequences  # noqa: E402
from motion_selection.features import SelectionConfig, compute_candidates  # noqa: E402
from motion_selection.run_selection import load_case_caches  # noqa: E402
from motion_selection.selector import select_segments  # noqa: E402


VIDEO_ID = "test1"
FPS = 30.0
CONTEXT_FRAMES = 30
FUTURE_FRAMES = 15
STATE_DIM = 131
TOP_K = 3
REGISTERED_GATE = {
    "max_normalized_entropy": 0.85,
    "min_top1_probability": 0.20,
    "min_top1_top2_margin": 0.05,
}
COCO_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
)


@dataclass(frozen=True)
class FrozenWAM:
    device: torch.device
    predictor: torch.nn.Module
    action_dynamics: torch.nn.Module
    past_dynamics: torch.nn.Module
    mean: np.ndarray
    std: np.ndarray
    checkpoint_paths: dict[str, Path]
    checkpoint_sha256: dict[str, str]
    train_videos: tuple[str, ...]
    validation_videos: tuple[str, ...]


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


def _select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def load_frozen_wam(device_name: str) -> FrozenWAM:
    device = _select_device(device_name)
    paths = {
        "action_prior_v1": WAM_ROOT / "output" / "v1" / "model" / "ski_wam_v1.pt",
        "past_only_v2": WAM_ROOT / "output" / "v2" / "model" / "past_only_dynamics.pt",
        "action_dynamics_v2_1": WAM_ROOT / "output" / "v2_1" / "model" / "posterior_conditioned_dynamics.pt",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing frozen WAM checkpoints: {missing}")

    v1_checkpoint, v1_models = load_v1_models(paths["action_prior_v1"], device)
    past_checkpoint = torch.load(paths["past_only_v2"], map_location="cpu", weights_only=False)
    past_model = PastOnlyDynamics(int(past_checkpoint["state_dim"]), 96, 16)
    past_model.load_state_dict(past_checkpoint["model"])
    past_model.to(device).eval()
    action_checkpoint = torch.load(paths["action_dynamics_v2_1"], map_location="cpu", weights_only=False)
    action_model = ChunkActionConditionedDynamics(int(action_checkpoint["state_dim"]), 96, 16, 16)
    action_model.load_state_dict(action_checkpoint["dynamics"])
    action_model.to(device).eval()

    mean = v1_checkpoint["mean"].cpu().numpy().astype(np.float32)
    std = v1_checkpoint["std"].cpu().numpy().astype(np.float32)
    for checkpoint in (past_checkpoint, action_checkpoint):
        np.testing.assert_allclose(mean, checkpoint["mean"].cpu().numpy(), rtol=0, atol=0)
        np.testing.assert_allclose(std, checkpoint["std"].cpu().numpy(), rtol=0, atol=0)
    if mean.shape != (STATE_DIM,) or std.shape != (STATE_DIM,) or np.any(std <= 0):
        raise ValueError(f"invalid normalization contract: mean={mean.shape}, std={std.shape}")
    return FrozenWAM(
        device=device,
        predictor=v1_models["predictor"],
        action_dynamics=action_model,
        past_dynamics=past_model,
        mean=mean,
        std=std,
        checkpoint_paths=paths,
        checkpoint_sha256={name: _sha256(path) for name, path in paths.items()},
        train_videos=tuple(v1_checkpoint["train_videos"]),
        validation_videos=tuple(v1_checkpoint["validation_videos"]),
    )


def recompute_formal_selection() -> tuple[list[Any], dict[str, Any], dict[str, Any]]:
    """Call the current selector; the recorded manifest is validation only."""
    config = SelectionConfig()
    cache = load_case_caches(VIDEO_ID)
    state, action, pose = cache["state"], cache["action"], cache["pose"]
    candidates, feature_summary = compute_candidates(
        states=state["states"],
        timestamps=state["timestamps"],
        quality_mask=state["quality_mask"],
        pose_timestamps=np.asarray(pose["timestamp"], dtype=np.float64),
        pose_boxes=np.asarray(pose["boxes_xyxy"], dtype=np.float32),
        wam_timestamps=action["current_timestamp"],
        wam_action_probability=action["action_probabilities"][:, 0],
        config=config,
    )
    selected = select_segments(candidates, config)
    if len(selected) != config.segment_count:
        raise RuntimeError(f"formal selector returned {len(selected)} ranges, expected {config.segment_count}")

    manifest_path = AI4SNOW_ROOT / "output" / "motion_selection_round1" / VIDEO_ID / "selection.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recomputed_bounds = [(int(item.start), int(item.stop)) for item in selected]
    recorded_bounds = [
        (int(item["state_frame_start"]), int(item["state_frame_end_exclusive"]))
        for item in manifest["segments"]
    ]
    if recomputed_bounds != recorded_bounds:
        raise RuntimeError(
            f"current selector differs from formal manifest: recomputed={recomputed_bounds}, recorded={recorded_bounds}"
        )
    provenance = {
        "selection_method": "current SelectionConfig + compute_candidates + select_segments",
        "ranges_source": "recomputed; not hardcoded",
        "formal_manifest": str(manifest_path.resolve()),
        "formal_manifest_match": True,
        "selector_config": config.to_dict(),
        "candidate_summary": feature_summary,
        "cache": {
            "foundation_pose": str(Path(cache["pose_path"]).resolve()),
            "ski_state": str(Path(cache["state_path"]).resolve()),
            "legacy_selector_action_feature": str(Path(cache["action_path"]).resolve()),
            "legacy_selector_action_feature_note": (
                "The frozen selector consumes this existing Action Prior cache as one 0.10-weight feature. "
                "No new pre-selection WAM inference was run."
            ),
        },
    }
    return selected, cache, provenance


def _segment_past(sequence: HumanMotionSequence) -> np.ndarray:
    rows = []
    for selected in sequence.selected_ranges:
        indices = np.flatnonzero(sequence.segment_ids == selected.segment_id)
        if len(indices) != CONTEXT_FRAMES:
            raise ValueError(
                f"segment {selected.segment_id} has {len(indices)} selected frames; WAM needs {CONTEXT_FRAMES}"
            )
        rows.append(sequence.states[indices])
    return np.stack(rows).astype(np.float32)


def _gate(uncertainty: dict[str, torch.Tensor]) -> torch.Tensor:
    return (
        (uncertainty["normalized_entropy"] <= REGISTERED_GATE["max_normalized_entropy"])
        & (uncertainty["top1_probability"] >= REGISTERED_GATE["min_top1_probability"])
        & (uncertainty["top1_top2_margin"] >= REGISTERED_GATE["min_top1_top2_margin"])
    )


@torch.no_grad()
def run_deployable_wam(past_raw: np.ndarray, models: FrozenWAM) -> dict[str, np.ndarray]:
    """Inference-only route: no future state is accepted by this function."""
    if past_raw.shape[1:] != (CONTEXT_FRAMES, STATE_DIM):
        raise ValueError(f"past input must be [B,{CONTEXT_FRAMES},{STATE_DIM}], got {past_raw.shape}")
    past = torch.from_numpy(((past_raw - models.mean) / models.std).astype(np.float32)).to(models.device)
    logits = models.predictor(past)
    probabilities = torch.softmax(logits, dim=-1)
    top3_sequences, top3_weights, uncertainty = joint_topk_action_sequences(logits, TOP_K)
    candidates = torch.stack(
        [models.action_dynamics(past, top3_sequences[:, rank]) for rank in range(TOP_K)], dim=1
    )
    top3_mixture = (candidates * top3_weights[:, :, None, None]).sum(dim=1)
    past_only = models.past_dynamics(past)
    gate_decision = _gate(uncertainty)
    official = torch.where(gate_decision[:, None, None], top3_mixture, past_only)
    result = {
        "official": official.cpu().numpy() * models.std + models.mean,
        "past_only": past_only.cpu().numpy() * models.std + models.mean,
        "prior_top1": candidates[:, 0].cpu().numpy() * models.std + models.mean,
        "prior_top3_mixture": top3_mixture.cpu().numpy() * models.std + models.mean,
        "top3_candidate_futures": candidates.cpu().numpy() * models.std + models.mean,
        "action_probabilities": probabilities.cpu().numpy(),
        "top3_sequences": top3_sequences.cpu().numpy(),
        "top3_weights": top3_weights.cpu().numpy(),
        "gate_decision": gate_decision.cpu().numpy(),
    }
    result.update({name: value.cpu().numpy() for name, value in uncertainty.items()})
    for key in ("official", "past_only", "prior_top1", "prior_top3_mixture", "top3_candidate_futures"):
        if not np.isfinite(result[key]).all():
            raise RuntimeError(f"WAM inference produced NaN/Inf in {key}")
    return result


def join_ground_truth(
    selection: list[Any],
    selector_state: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Join future data only after deployable inference has completed."""
    state = np.asarray(selector_state["states"], dtype=np.float32)
    quality = np.asarray(selector_state["quality_mask"], dtype=np.int8)
    targets, masks = [], []
    for selected in selection:
        start = int(selected.stop)
        stop = start + FUTURE_FRAMES
        if stop > len(state):
            raise RuntimeError(f"segment ending at {start} has no complete {FUTURE_FRAMES}-frame future")
        targets.append(state[start:stop])
        masks.append(quality[start:stop])
    return np.stack(targets), np.stack(masks)


def _sanity_metrics(prediction: np.ndarray, target: np.ndarray, quality: np.ndarray) -> dict[str, Any]:
    valid = quality > 0
    if not np.any(valid):
        return {"available": False, "unavailable_reason": "no valid future frames"}
    difference = prediction - target
    pose_error = np.linalg.norm(difference[..., :34].reshape(*difference.shape[:2], 17, 2), axis=-1)
    return {
        "available": True,
        "valid_future_frames": int(valid.sum()),
        "normalized_pose_mean_joint_l2": float(pose_error[valid].mean()),
        "state_mse": float(np.mean(np.square(difference[valid]))),
        "descriptor_mae": float(np.mean(np.abs(difference[..., 119:131][valid]))),
        "role": "three selected-window integration sanity check; not a benchmark or generalization estimate",
    }


def _put_centered(frame: np.ndarray, text: str, y: int, scale: float, color: tuple[int, int, int]) -> None:
    size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0]
    cv2.putText(frame, text, ((frame.shape[1] - size[0]) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def _draw_pose(
    frame: np.ndarray,
    state: np.ndarray,
    center: tuple[int, int],
    color: tuple[int, int, int],
    scale: float = 125.0,
) -> None:
    pose = np.clip(np.asarray(state[:34]).reshape(17, 2), -3.0, 3.0)
    points = np.rint(pose * scale + np.asarray(center)).astype(np.int32)
    for left, right in COCO_EDGES:
        cv2.line(frame, tuple(points[left]), tuple(points[right]), color, 3, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, tuple(point), 5, (245, 245, 245), -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(point), 5, color, 2, cv2.LINE_AA)


def _writer(path: Path, size: tuple[int, int]) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer: {path}")
    return writer


def render_selected_motion(sequence: HumanMotionSequence, path: Path) -> dict[str, Any]:
    size = (720, 720)
    writer = _writer(path, size)
    frame_count = 0
    ranges = {item.segment_id: item for item in sequence.selected_ranges}
    for segment_index, selected in enumerate(sequence.selected_ranges):
        if segment_index:
            for _ in range(15):
                frame = np.full((size[1], size[0], 3), 20, dtype=np.uint8)
                _put_centered(frame, "SEGMENT DISCONTINUITY", 330, 0.75, (80, 210, 255))
                _put_centered(frame, f"next: {selected.start_sec:.2f}-{selected.end_sec:.2f} s", 380, 0.65, (220, 220, 220))
                writer.write(frame); frame_count += 1
        indices = np.flatnonzero(sequence.segment_ids == selected.segment_id)
        for local, index in enumerate(indices):
            frame = np.full((size[1], size[0], 3), 26, dtype=np.uint8)
            _put_centered(frame, "WAM INPUT: SELECTED HUMAN MOTION", 48, 0.67, (235, 235, 235))
            _put_centered(frame, f"Segment {selected.segment_id + 1} | {ranges[selected.segment_id].start_sec:.2f}-{ranges[selected.segment_id].end_sec:.2f} s", 86, 0.6, (80, 210, 255))
            _draw_pose(frame, sequence.states[index], (360, 380), (70, 200, 255))
            cv2.putText(frame, f"global t={sequence.timestamps[index]:.3f}s  frame={local + 1}/{len(indices)}", (36, 680), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (210, 210, 210), 1, cv2.LINE_AA)
            writer.write(frame); frame_count += 1
    writer.release()
    return inspect_video(path, expected_frames=frame_count)


def render_real_vs_modeled(
    sequence: HumanMotionSequence,
    target: np.ndarray,
    official: np.ndarray,
    gate: np.ndarray,
    path: Path,
) -> tuple[dict[str, Any], Path]:
    size = (1280, 720)
    writer = _writer(path, size)
    frame_count = 0
    samples: list[np.ndarray] = []
    for segment_index, selected in enumerate(sequence.selected_ranges):
        if segment_index:
            for _ in range(15):
                frame = np.full((size[1], size[0], 3), 18, dtype=np.uint8)
                _put_centered(frame, "SEGMENT DISCONTINUITY", 340, 0.85, (80, 210, 255))
                writer.write(frame); frame_count += 1
        indices = np.flatnonzero(sequence.segment_ids == selected.segment_id)
        route = "TOP-3 MIXTURE" if bool(gate[segment_index]) else "PAST-ONLY FALLBACK"
        for local in range(CONTEXT_FRAMES + FUTURE_FRAMES):
            frame = np.full((size[1], size[0], 3), 25, dtype=np.uint8)
            cv2.line(frame, (640, 100), (640, 650), (85, 85, 85), 2)
            phase = "OBSERVED CONTEXT" if local < CONTEXT_FRAMES else "PREDICTED FUTURE"
            _put_centered(frame, f"Segment {selected.segment_id + 1} | {phase} | {route}", 48, 0.67, (235, 235, 235))
            cv2.putText(frame, "GROUND TRUTH", (220, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 220, 120), 2, cv2.LINE_AA)
            cv2.putText(frame, "WAM OFFICIAL", (850, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 210, 255), 2, cv2.LINE_AA)
            if local < CONTEXT_FRAMES:
                left_state = right_state = sequence.states[indices[local]]
                caption = f"history {local + 1}/{CONTEXT_FRAMES}"
            else:
                future_index = local - CONTEXT_FRAMES
                left_state = target[segment_index, future_index]
                right_state = official[segment_index, future_index]
                caption = f"future {future_index + 1}/{FUTURE_FRAMES}"
            _draw_pose(frame, left_state, (320, 380), (90, 220, 120))
            _draw_pose(frame, right_state, (960, 380), (80, 210, 255))
            _put_centered(frame, caption, 685, 0.58, (210, 210, 210))
            writer.write(frame); frame_count += 1
            if local in (CONTEXT_FRAMES, CONTEXT_FRAMES + 7, CONTEXT_FRAMES + 14):
                samples.append(frame.copy())
    writer.release()
    contact_path = path.with_name("real_vs_modeled_contact_sheet.jpg")
    thumbs = [cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA) for frame in samples]
    sheet = np.vstack([np.hstack(thumbs[row:row + 3]) for row in range(0, len(thumbs), 3)])
    if not cv2.imwrite(str(contact_path), sheet):
        raise RuntimeError(f"failed to write {contact_path}")
    return inspect_video(path, expected_frames=frame_count), contact_path


def inspect_video(path: Path, expected_frames: int | None = None) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return {"path": str(path.resolve()), "decodable": False, "decoded_frames": 0}
    decoded = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        decoded += 1
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    return {
        "path": str(path.resolve()),
        "exists_nonempty": bool(path.is_file() and path.stat().st_size > 0),
        "decodable": decoded > 0,
        "decoded_frames": decoded,
        "expected_frames": expected_frames,
        "expected_frame_match": expected_frames is None or decoded == expected_frames,
        "fps": fps,
        "width": width,
        "height": height,
    }


def _save_wam_pt(
    path: Path,
    inference: dict[str, np.ndarray],
    past: np.ndarray,
    target: np.ndarray,
    target_quality: np.ndarray,
    selected_ranges: list[dict[str, Any]],
    models: FrozenWAM,
) -> None:
    tensors = {
        key: torch.from_numpy(value.copy())
        for key, value in inference.items()
        if isinstance(value, np.ndarray)
    }
    torch.save({
        "schema": "Ski-WAM-Integration-v1",
        "video_id": VIDEO_ID,
        "past": torch.from_numpy(past.copy()),
        "ground_truth_future": torch.from_numpy(target.copy()),
        "ground_truth_quality": torch.from_numpy(target_quality.copy()),
        **tensors,
        "selected_ranges": selected_ranges,
        "metadata": {
            "state_schema": "SkiState-v0",
            "action_prior": "three-slot categorical distribution, K=16 per slot",
            "top_k": TOP_K,
            "registered_gate": REGISTERED_GATE,
            "future_frames": FUTURE_FRAMES,
            "future_seconds": FUTURE_FRAMES / FPS,
            "deployable_inference_reads_ground_truth_future": False,
            "action_prior_exact_classification_required": "NO",
            "checkpoint_paths": {name: str(value.resolve()) for name, value in models.checkpoint_paths.items()},
            "checkpoint_sha256": models.checkpoint_sha256,
        },
    }, path)


def _report_text(summary: dict[str, Any]) -> str:
    ranges = ", ".join(
        f"{item['start_sec']:.2f}-{item['end_sec']:.2f}s ({item['frames']} frames)"
        for item in summary["selected_ranges"]
    )
    routes = ", ".join(item["official_route"] for item in summary["segments"])
    return "\n".join([
        "# WORLD ACTION MODEL INTEGRATION v1",
        "",
        "## A. Input",
        "",
        "- video: test1",
        f"- selected ranges: {ranges}",
        "- range source: current frozen Motion Selection recomputation (formal manifest matched)",
        "",
        "## B. Human Motion Sequence",
        "",
        f"- segments: {len(summary['selected_ranges'])}",
        f"- frames: {summary['human_motion_sequence']['frames']}",
        f"- fps: {summary['human_motion_sequence']['fps']}",
        f"- state_dim: {summary['human_motion_sequence']['state_dim']}",
        f"- action_dim: {summary['human_motion_sequence']['action_dim']}",
        "- State Representation: 131D SkiState-v0: normalized COCO17 pose, confidence, velocity, acceleration, and 12 motion descriptors.",
        "- Action Representation: adjacent-frame 131D state delta for the saved sequence; the learned WAM action is a three-slot discrete latent-token distribution.",
        "- Segment Boundary: global timestamps and segment_ids are retained; the two cross-range deltas are zero with action_valid_mask=false.",
        "",
        "## C. World Action Model",
        "",
        "- existing model reused: Ski-WAM v1 Action Prior + v2 Past-only Dynamics + v2.1 posterior-conditioned Dynamics + v2.2 registered uncertainty gate.",
        "- model / method: Top-3 complete latent-action sequence mixture; fixed entropy/probability/margin gate; Past-only fallback.",
        "- input: three automatically selected 30-frame HumanMotionSequence contexts.",
        "- output: one 15-frame (0.5s) future per context, latent action distributions/Top-3 tokens, uncertainty, gate decisions, and diagnostic routes.",
        "- actual modeling behavior: future-motion prediction + latent action modeling.",
        f"- official routes: {routes}",
        "- Action Prior exact classification required: NO; inference consumes a distribution and falls back when uncertain.",
        "- evidence scope: test1 is included in the frozen WAM training split, so this is an integration/regression result, not generalization evidence.",
        "",
        "## D. Result",
        "",
        "- Foundation -> Motion Selection: PASS",
        "- Motion Selection -> HumanMotionSequence: PASS",
        "- HumanMotionSequence -> WAM: PASS",
        "- Human Motion Modeling: PASS",
        "- Visualization: PASS",
        "- Visual QA note: the prediction is decodable and temporally aligned, but the frozen 2D pose/WAM geometry remains qualitative and sometimes anatomically distorted.",
        "",
        f"Overall: {summary['status']}",
        "",
    ])


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
        raise FileExistsError(f"{output_dir} is not empty; pass --force to replace integration-v1 files")
    output_dir.mkdir(parents=True, exist_ok=True)

    selection, cache, selection_provenance = recompute_formal_selection()
    demo = cache["demo"]
    expected_video = (AI4SNOW_ROOT / "input" / "test1.MOV").resolve()
    actual_video = Path(demo["video"]["path"]).resolve()
    if actual_video != expected_video:
        raise RuntimeError(f"test1 source mismatch: {actual_video} != {expected_video}")
    source = SourceSpec(
        video_id=VIDEO_ID,
        video_path=actual_video,
        pose_path=Path(demo["foundation"]["pose_sequence_path"]).resolve(),
        profile_path=Path(demo["foundation"]["profile_path"]).resolve(),
    )
    sequence = build_human_motion_sequence(source, selection, target_fps=FPS)
    motion_path = output_dir / "motion_sequence.pt"
    torch.save(sequence.to_torch_payload(), motion_path)

    # Verify the adapter's selected state rows are exactly those used by the selector.
    selector_states = np.asarray(cache["state"]["states"], dtype=np.float32)
    expected_selected = np.concatenate([selector_states[item.start:item.stop] for item in selection])
    np.testing.assert_allclose(sequence.states, expected_selected, rtol=0, atol=2e-5)

    models = load_frozen_wam(args.device)
    past = _segment_past(sequence)
    inference_start = time.perf_counter()
    inference = run_deployable_wam(past, models)
    inference_runtime = time.perf_counter() - inference_start
    target, target_quality = join_ground_truth(selection, cache["state"])

    ranges = [item.to_dict() for item in sequence.selected_ranges]
    route_names = ("official", "past_only", "prior_top1", "prior_top3_mixture")
    metrics = {name: _sanity_metrics(inference[name], target, target_quality) for name in route_names}
    per_segment = []
    for index, selected in enumerate(ranges):
        uncertainty = {
            key: float(inference[key][index])
            for key in ("normalized_entropy", "top1_probability", "top1_top2_margin", "selected_joint_probability_mass")
        }
        per_segment.append({
            "segment_id": selected["segment_id"],
            "range_sec": [selected["start_sec"], selected["end_sec"]],
            "context_frames": CONTEXT_FRAMES,
            "future_frames": FUTURE_FRAMES,
            "top3_action_sequences": inference["top3_sequences"][index].astype(int).tolist(),
            "top3_mixture_weights": inference["top3_weights"][index].tolist(),
            "uncertainty": uncertainty,
            "gate_pass": bool(inference["gate_decision"][index]),
            "official_route": "TOP3_MIXTURE" if bool(inference["gate_decision"][index]) else "PAST_ONLY_FALLBACK",
        })

    wam_pt_path = output_dir / "wam_result.pt"
    _save_wam_pt(wam_pt_path, inference, past, target, target_quality, ranges, models)
    selected_video_path = output_dir / "world_action_motion.mp4"
    comparison_video_path = output_dir / "real_vs_modeled.mp4"
    selected_video_check = render_selected_motion(sequence, selected_video_path)
    comparison_video_check, contact_sheet_path = render_real_vs_modeled(
        sequence, target, inference["official"], inference["gate_decision"], comparison_video_path
    )
    visualization_pass = all(
        item["exists_nonempty"] and item["decodable"] and item["expected_frame_match"]
        for item in (selected_video_check, comparison_video_check)
    ) and contact_sheet_path.is_file() and contact_sheet_path.stat().st_size > 0
    if not visualization_pass:
        raise RuntimeError("visualization artifact validation failed")

    summary = {
        "schema": "Ski-WAM-Integration-v1-summary",
        "video_id": VIDEO_ID,
        "status": "WORLD ACTION MODEL INTEGRATION v1: PASS",
        "pipeline": "Video -> Foundation -> Motion Selection -> HumanMotionSequence -> World Action Model -> Output",
        "input": {
            "video": str(actual_video),
            "foundation_pose_sequence": str(source.pose_path),
            "foundation_recomputed": False,
        },
        "selection": selection_provenance,
        "selected_ranges": ranges,
        "human_motion_sequence": {
            "schema": "HumanMotionSequence-v1",
            "frames": int(len(sequence.states)),
            "segments": len(sequence.selected_ranges),
            "fps": sequence.fps,
            "state_dim": sequence.state_dim,
            "action_dim": sequence.action_dim,
            "valid_frames": int(sequence.valid_mask.sum()),
            "valid_actions": int(sequence.action_valid_mask.sum()),
            "boundary_transition_indices": sequence.metadata["boundary_transition_indices"],
            "state_feature_names": list(FEATURE_NAMES),
        },
        "wam": {
            "existing_models_reused": ["Ski-WAM v1 Action Prior", "Ski-WAM v2 Past-only Dynamics", "Ski-WAM v2.1 posterior-conditioned Dynamics", "Ski-WAM v2.2 registered uncertainty gate"],
            "actual_modeling_behavior": ["future-motion prediction", "latent action modeling"],
            "context_frames": CONTEXT_FRAMES,
            "future_frames": FUTURE_FRAMES,
            "latent_action_slots": 3,
            "latent_action_codebook_size": 16,
            "top_k": TOP_K,
            "registered_gate": REGISTERED_GATE,
            "action_prior_exact_classification_required": "NO",
            "deployable_inference_reads_ground_truth_future": False,
            "device": str(models.device),
            "checkpoint_paths": {name: str(value.resolve()) for name, value in models.checkpoint_paths.items()},
            "checkpoint_sha256": models.checkpoint_sha256,
            "train_videos": list(models.train_videos),
            "validation_videos": list(models.validation_videos),
            "evidence_scope": "integration/regression only; test1 is in the frozen training split",
        },
        "segments": per_segment,
        "sanity_metrics": metrics,
        "result": {
            "foundation_to_selection": "PASS",
            "selection_to_human_motion_sequence": "PASS",
            "human_motion_sequence_to_wam": "PASS",
            "human_motion_modeling": "PASS",
            "visualization": "PASS",
            "visual_quality_risk": "Frozen 2D pose and predicted skeleton geometry are qualitative and sometimes anatomically distorted",
        },
        "runtime": {
            "wam_inference_s": inference_runtime,
            "total_s": float(time.perf_counter() - started),
        },
        "artifacts": {
            "motion_sequence_pt": str(motion_path.resolve()),
            "wam_result_pt": str(wam_pt_path.resolve()),
            "wam_result_json": str((output_dir / "wam_result.json").resolve()),
            "world_action_motion_video": selected_video_check,
            "real_vs_modeled_video": comparison_video_check,
            "real_vs_modeled_contact_sheet": str(contact_sheet_path.resolve()),
            "report": str((output_dir / "WORLD_ACTION_MODEL_V1_REPORT.md").resolve()),
        },
        "scope_guards": {
            "test1_only": True,
            "foundation_inference_called": False,
            "selector_modified": False,
            "casi_called": False,
            "new_training_run": False,
        },
    }
    _write_json(output_dir / "wam_result.json", summary)
    (output_dir / "WORLD_ACTION_MODEL_V1_REPORT.md").write_text(_report_text(summary), encoding="utf-8")
    print(json.dumps(_json_ready({
        "status": summary["status"],
        "selected_ranges": ranges,
        "segments": per_segment,
        "metrics": metrics,
        "output_dir": output_dir,
    }), indent=2, ensure_ascii=False))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run test1 World Action Model Integration v1")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=AI4SNOW_ROOT / "output" / "world_action_model_v1" / VIDEO_ID,
    )
    parser.add_argument("--device", default="cpu", choices=("auto", "cpu", "mps"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
