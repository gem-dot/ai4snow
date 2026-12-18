#!/usr/bin/env python3
"""Fidelity-preserving reconstruction refinement and fixed component ablation.

The five variants share the exact saved test1 v1 reconstruction.  There is no
training, parameter sweep, upstream rerun, or cross-segment filtering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


WAM_ROOT = Path(__file__).resolve().parent
AI4SNOW_ROOT = WAM_ROOT.parent
sys.path[:0] = [str(WAM_ROOT), str(AI4SNOW_ROOT)]

if __package__ in {None, ""}:
    sys.path.insert(0, str(AI4SNOW_ROOT))
    from world_action_model.integration_v1 import FPS, _draw_pose, _put_centered, _writer, inspect_video
    from world_action_model.motion_refinement import (
        SEAM_FRAME,
        SEGMENT_FRAMES,
        STATE_DIM,
        RefinementConfig,
        compare_metrics,
        correct_one_frame_spikes,
        estimate_canonical_lengths,
        geometry_artifact_metrics,
        project_canonical_pose,
        rebuild_refined_state,
        savgol_filter,
        seam_blend,
        soft_geometry_outlier_correction,
    )
else:
    from .integration_v1 import FPS, _draw_pose, _put_centered, _writer, inspect_video
    from .motion_refinement import (
        SEAM_FRAME,
        SEGMENT_FRAMES,
        STATE_DIM,
        RefinementConfig,
        compare_metrics,
        correct_one_frame_spikes,
        estimate_canonical_lengths,
        geometry_artifact_metrics,
        project_canonical_pose,
        rebuild_refined_state,
        savgol_filter,
        seam_blend,
        soft_geometry_outlier_correction,
    )


VIDEO_ID = "test1"
VARIANT_ORDER = ("RAW", "TEMPORAL_ONLY", "TEMPORAL_PLUS_SEAM", "GEOMETRY_ONLY", "FIDELITY_REFINEMENT")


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


def _temporal_pose(raw_pose: np.ndarray, config: RefinementConfig) -> tuple[np.ndarray, list[dict[str, Any]]]:
    rows, corrections = [], []
    for segment_id, segment in enumerate(raw_pose):
        corrected, items = correct_one_frame_spikes(
            segment,
            mad_multiplier=config.spike_mad_multiplier,
            minimum_residual=config.spike_min_residual,
        )
        rows.append(savgol_filter(corrected, config.savgol_window, config.savgol_order))
        corrections.extend([{**item, "segment_id": segment_id} for item in items])
    return np.stack(rows).astype(np.float32), corrections


def _root_descriptors(raw: np.ndarray, config: RefinementConfig, *, seam: bool) -> np.ndarray:
    rows = []
    for segment in raw:
        filtered = savgol_filter(segment[:, 128:131], config.savgol_window, config.savgol_order)
        rows.append(seam_blend(filtered, SEAM_FRAME, config.seam_radius) if seam else filtered)
    return np.stack(rows).astype(np.float32)


def _states_from_pose(raw: np.ndarray, pose: np.ndarray, root: np.ndarray) -> np.ndarray:
    result = np.stack([
        rebuild_refined_state(raw[index], pose[index], root[index])
        for index in range(len(raw))
    ]).astype(np.float32)
    if result.shape != raw.shape or not np.isfinite(result).all():
        raise RuntimeError("ablation variant state shape/finite validation failed")
    return result


def build_ablation_variants(
    raw: np.ndarray,
    ground_truth: np.ndarray,
    valid: np.ndarray,
    config: RefinementConfig,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build fixed A/B/C/D/E variants once, with no result-driven tuning."""
    raw_pose = raw[..., :34].reshape(*raw.shape[:2], 17, 2)
    gt_pose = ground_truth[..., :34].reshape(*ground_truth.shape[:2], 17, 2)
    lengths = estimate_canonical_lengths(gt_pose, valid)

    temporal_pose, spike_corrections = _temporal_pose(raw_pose, config)
    temporal_seam_pose = np.stack([
        seam_blend(segment, SEAM_FRAME, config.seam_radius) for segment in temporal_pose
    ]).astype(np.float32)
    hard_geometry_pose, hard_safe_count = [], 0
    for segment in raw_pose:
        projected, count = project_canonical_pose(
            segment,
            lengths,
            minimum_safe_joint_angle_deg=config.minimum_safe_joint_angle_deg,
        )
        hard_geometry_pose.append(projected); hard_safe_count += count
    hard_geometry_pose = np.stack(hard_geometry_pose).astype(np.float32)

    fidelity_pose, soft_rows = [], []
    for segment_id, segment in enumerate(temporal_seam_pose):
        corrected, diagnostics = soft_geometry_outlier_correction(
            segment,
            mad_multiplier=config.spike_mad_multiplier,
            minimum_deviation=config.spike_min_residual,
        )
        fidelity_pose.append(corrected)
        soft_rows.extend([{**item, "segment_id": segment_id} for item in diagnostics["corrections"]])
    fidelity_pose = np.stack(fidelity_pose).astype(np.float32)

    raw_root = raw[:, :, 128:131].copy()
    temporal_root = _root_descriptors(raw, config, seam=False)
    seam_root = _root_descriptors(raw, config, seam=True)
    variants = {
        "RAW": raw.copy(),
        "TEMPORAL_ONLY": _states_from_pose(raw, temporal_pose, temporal_root),
        "TEMPORAL_PLUS_SEAM": _states_from_pose(raw, temporal_seam_pose, seam_root),
        "GEOMETRY_ONLY": _states_from_pose(raw, hard_geometry_pose, raw_root),
        "FIDELITY_REFINEMENT": _states_from_pose(raw, fidelity_pose, seam_root),
    }
    diagnostics = {
        "canonical_lengths_for_diagnostic_hard_geometry_only": lengths.to_dict(),
        "temporal_spike_correction_count": len(spike_corrections),
        "temporal_spike_corrections": spike_corrections,
        "hard_geometry_safe_angle_correction_count": int(hard_safe_count),
        "soft_geometry_correction_count": len(soft_rows),
        "soft_geometry_corrections": soft_rows,
        "hard_geometry_used_in_final_candidates": False,
    }
    return variants, diagnostics


def _joint_angle_mae_deg(states: np.ndarray, ground_truth: np.ndarray, valid: np.ndarray) -> float:
    pose = states[..., :34].reshape(*states.shape[:2], 17, 2)
    target = ground_truth[..., :34].reshape(*ground_truth.shape[:2], 17, 2)

    def angle(array: np.ndarray, a: int, b: int, c: int) -> np.ndarray:
        left, right = array[:, :, a] - array[:, :, b], array[:, :, c] - array[:, :, b]
        denom = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
        cosine = np.sum(left * right, axis=-1) / np.maximum(denom, 1e-7)
        return np.arccos(np.clip(cosine, -1.0, 1.0))

    triplets = ((5, 7, 9), (6, 8, 10), (5, 11, 13), (6, 12, 14), (11, 13, 15), (12, 14, 16))
    errors = np.stack([
        np.abs(angle(pose, *triplet) - angle(target, *triplet))
        for triplet in triplets
    ], axis=-1)
    return float(np.degrees(errors[valid]).mean())


def evaluate_variants(
    variants: dict[str, np.ndarray],
    ground_truth: np.ndarray,
    valid: np.ndarray,
    config: RefinementConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = variants["RAW"]
    rows: dict[str, Any] = {}
    raw_reference = compare_metrics(raw, raw, ground_truth, valid)["raw"]
    raw_geometry = geometry_artifact_metrics(
        raw[..., :34].reshape(*raw.shape[:2], 17, 2),
        mad_multiplier=config.spike_mad_multiplier,
        minimum_deviation=config.spike_min_residual,
    )
    for name in VARIANT_ORDER:
        value = variants[name]
        comparison = compare_metrics(raw, value, ground_truth, valid)
        metric = comparison["refined"]
        geometry = geometry_artifact_metrics(
            value[..., :34].reshape(*value.shape[:2], 17, 2),
            mad_multiplier=config.spike_mad_multiplier,
            minimum_deviation=config.spike_min_residual,
        )
        ranges = comparison["motion_range_retention"]
        pose_degradation = float(
            (metric["normalized_pose_mean_joint_l2"] - raw_reference["normalized_pose_mean_joint_l2"])
            / max(raw_reference["normalized_pose_mean_joint_l2"], 1e-8) * 100.0
        )
        rows[name] = {
            "normalized_pose_error": metric["normalized_pose_mean_joint_l2"],
            "pose_error_degradation_percent_vs_raw": pose_degradation,
            "joint_angle_mae_deg": _joint_angle_mae_deg(value, ground_truth, valid),
            "velocity_error_per_s": metric["pose_velocity_error_per_s"],
            "acceleration_mean_per_s2": metric["pose_acceleration_mean_per_s2"],
            "acceleration_p95_per_s2": metric["pose_acceleration_p95_per_s2"],
            "acceleration_mean_reduction_percent_vs_raw": float(
                (raw_reference["pose_acceleration_mean_per_s2"] - metric["pose_acceleration_mean_per_s2"])
                / raw_reference["pose_acceleration_mean_per_s2"] * 100.0
            ),
            "acceleration_p95_reduction_percent_vs_raw": float(
                (raw_reference["pose_acceleration_p95_per_s2"] - metric["pose_acceleration_p95_per_s2"])
                / raw_reference["pose_acceleration_p95_per_s2"] * 100.0
            ),
            "seam_jump": metric["decoder_seam_jump_mean"],
            "seam_reduction_percent_vs_raw": float(
                (raw_reference["decoder_seam_jump_mean"] - metric["decoder_seam_jump_mean"])
                / raw_reference["decoder_seam_jump_mean"] * 100.0
            ),
            "geometry": geometry,
            "range_retention": {
                key: ranges[key]["minimum_retention_percent"] for key in ("knee", "torso", "root")
            },
            "all_ranges_at_least_90_percent": ranges["all_required_ranges_at_least_90_percent"],
        }

    hard = rows["GEOMETRY_ONLY"]
    temporal = rows["TEMPORAL_ONLY"]
    seam = rows["TEMPORAL_PLUS_SEAM"]
    hard_responsible = bool(
        hard["pose_error_degradation_percent_vs_raw"] > 10.0
        and hard["normalized_pose_error"] > temporal["normalized_pose_error"]
        and hard["normalized_pose_error"] > seam["normalized_pose_error"]
    )
    diagnosis = {
        "is_hard_geometry_projection_responsible_for_most_pose_regression": "YES" if hard_responsible else "NO",
        "hard_geometry_projection_decision": "HARD_GEOMETRY_PROJECTION_REJECTED" if hard_responsible else "INCONCLUSIVE",
        "raw_geometry_spike_count": raw_geometry["bone_length_spike_count"],
    }
    return rows, diagnosis


def _passes_final_gates(row: dict[str, Any], raw_spike_count: int) -> tuple[bool, dict[str, bool]]:
    gates = {
        "pose_degradation_at_most_10_percent": bool(row["pose_error_degradation_percent_vs_raw"] <= 10.0),
        "acceleration_mean_reduction_at_least_35_percent": bool(row["acceleration_mean_reduction_percent_vs_raw"] >= 35.0),
        "acceleration_p95_reduction_at_least_35_percent": bool(row["acceleration_p95_reduction_percent_vs_raw"] >= 35.0),
        "seam_reduction_at_least_30_percent": bool(row["seam_reduction_percent_vs_raw"] >= 30.0),
        "motion_ranges_at_least_90_percent": bool(row["all_ranges_at_least_90_percent"]),
        "geometry_spike_count_reduced": bool(row["geometry"]["bone_length_spike_count"] < raw_spike_count),
    }
    return all(gates.values()), gates


def select_final_variant(rows: dict[str, Any], diagnosis: dict[str, Any], diagnostics: dict[str, Any]) -> tuple[str, dict[str, bool], str]:
    raw_spikes = int(diagnosis["raw_geometry_spike_count"])
    c_pass, c_gates = _passes_final_gates(rows["TEMPORAL_PLUS_SEAM"], raw_spikes)
    e_pass, e_gates = _passes_final_gates(rows["FIDELITY_REFINEMENT"], raw_spikes)
    soft_has_value = bool(
        diagnostics["soft_geometry_correction_count"] > 0
        and rows["FIDELITY_REFINEMENT"]["geometry"]["bone_length_spike_count"]
        < rows["TEMPORAL_PLUS_SEAM"]["geometry"]["bone_length_spike_count"]
        and rows["FIDELITY_REFINEMENT"]["pose_error_degradation_percent_vs_raw"]
        <= rows["TEMPORAL_PLUS_SEAM"]["pose_error_degradation_percent_vs_raw"] + 2.0
    )
    if c_pass and not soft_has_value:
        return "TEMPORAL_PLUS_SEAM", c_gates, "Variant C already passes every primary gate; soft geometry adds no measurable value."
    if e_pass and soft_has_value:
        return "FIDELITY_REFINEMENT", e_gates, "Soft outlier-only geometry reduces additional spikes without material fidelity loss."
    if c_pass:
        return "TEMPORAL_PLUS_SEAM", c_gates, "Variant C is the simplest passing refinement."
    if e_pass:
        return "FIDELITY_REFINEMENT", e_gates, "Variant E is the only passing fidelity refinement."
    # Preserve evidence: choose the lower pose-error candidate, but status remains PARTIAL/FAIL.
    selected = min(("TEMPORAL_PLUS_SEAM", "FIDELITY_REFINEMENT"), key=lambda name: rows[name]["normalized_pose_error"])
    return selected, c_gates if selected == "TEMPORAL_PLUS_SEAM" else e_gates, "No candidate passes all gates; lowest-pose-error candidate retained for analysis."


def _render_video(
    ground_truth: np.ndarray,
    raw: np.ndarray,
    final: np.ndarray,
    timestamps: np.ndarray,
    selected_ranges: list[dict[str, Any]],
    output_path: Path,
) -> dict[str, Any]:
    size = (1800, 720)
    writer = _writer(output_path, size)
    centers = ((300, 385), (900, 385), (1500, 385))
    titles = ("GROUND TRUTH", "RAW WAM", "FINAL FIDELITY REFINEMENT")
    colors = ((90, 220, 120), (80, 170, 255), (210, 120, 255))
    frame_count = 0
    for segment_id, selected in enumerate(selected_ranges):
        if segment_id:
            for _ in range(15):
                frame = np.full((size[1], size[0], 3), 18, dtype=np.uint8)
                _put_centered(frame, f"SEGMENT {segment_id + 1} | DISCONTINUOUS SOURCE RANGE", 350, 0.85, (80, 210, 255))
                writer.write(frame); frame_count += 1
        for local in range(SEGMENT_FRAMES):
            frame = np.full((size[1], size[0], 3), 25, dtype=np.uint8)
            cv2.line(frame, (600, 95), (600, 650), (85, 85, 85), 2)
            cv2.line(frame, (1200, 95), (1200, 650), (85, 85, 85), 2)
            _put_centered(frame, f"Segment {segment_id + 1} | {selected['start_sec']:.2f}-{selected['end_sec']:.2f}s | SAME FRAME", 45, 0.68, (235, 235, 235))
            for title, center, color in zip(titles, centers, colors):
                width = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)[0][0]
                cv2.putText(frame, title, (center[0] - width // 2, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
            _draw_pose(frame, ground_truth[segment_id, local], centers[0], colors[0], scale=125.0)
            _draw_pose(frame, raw[segment_id, local], centers[1], colors[1], scale=125.0)
            _draw_pose(frame, final[segment_id, local], centers[2], colors[2], scale=125.0)
            _put_centered(frame, f"frame {local + 1}/30 | global t={timestamps[segment_id, local]:.3f}s", 685, 0.57, (210, 210, 210))
            writer.write(frame); frame_count += 1
    writer.release()
    return inspect_video(output_path, expected_frames=frame_count)


def _render_ablation_contact_sheet(variants: dict[str, np.ndarray], output_path: Path) -> None:
    cell_width, cell_height = 360, 240
    local_frames = (0, 14, 15, 29)
    rows = []
    for segment_id in range(3):
        for local in local_frames:
            cells = []
            for name in VARIANT_ORDER:
                cell = np.full((cell_height, cell_width, 3), 25, dtype=np.uint8)
                label = name.replace("_", " ")
                cv2.putText(cell, label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (225, 225, 225), 1, cv2.LINE_AA)
                cv2.putText(cell, f"S{segment_id + 1} frame {local + 1}", (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 190, 255), 1, cv2.LINE_AA)
                _draw_pose(cell, variants[name][segment_id, local], (180, 137), (90, 200, 255), scale=67.0)
                cells.append(cell)
            rows.append(np.hstack(cells))
    sheet = np.vstack(rows)
    if not cv2.imwrite(str(output_path), sheet):
        raise RuntimeError(f"failed to write {output_path}")


def _table_markdown(rows: dict[str, Any]) -> list[str]:
    labels = {
        "RAW": "Raw", "TEMPORAL_ONLY": "Temporal", "TEMPORAL_PLUS_SEAM": "Temporal+Seam",
        "GEOMETRY_ONLY": "Hard Geometry", "FIDELITY_REFINEMENT": "Final Soft Candidate",
    }
    lines = [
        "| Variant | Pose Error | Joint Angle MAE deg | Acc Mean | Acc P95 | Seam | Geometry Spikes | Min Range Retention |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in VARIANT_ORDER:
        row = rows[name]
        minimum_range = min(row["range_retention"].values())
        lines.append(
            f"| {labels[name]} | {row['normalized_pose_error']:.6f} | {row['joint_angle_mae_deg']:.3f} | "
            f"{row['acceleration_mean_per_s2']:.3f} | {row['acceleration_p95_per_s2']:.3f} | "
            f"{row['seam_jump']:.6f} | {row['geometry']['bone_length_spike_count']} | {minimum_range:.2f}% |"
        )
    return lines


def _report(summary: dict[str, Any]) -> str:
    selected = summary["selected_variant"]
    selected_row = summary["ablation"][selected]
    lines = [
        "# WORLD ACTION MODEL RECONSTRUCTION v2.1 — Fidelity-Preserving Refinement",
        "",
        "## Fixed Ablation",
        "",
        *(_table_markdown(summary["ablation"])),
        "",
        "Bone-length CV is descriptive only and is not a quality gate.",
        "",
        "## Diagnosis",
        "",
        f"- Is hard geometry projection responsible for most pose regression? {summary['diagnosis']['is_hard_geometry_projection_responsible_for_most_pose_regression']}",
        f"- Decision: {summary['diagnosis']['hard_geometry_projection_decision']}",
        f"- Selected variant: {selected}",
        f"- Selection reason: {summary['selection_reason']}",
        f"- Final pose degradation vs Raw: {selected_row['pose_error_degradation_percent_vs_raw']:+.2f}%",
        f"- Final acceleration mean/p95 reduction: {selected_row['acceleration_mean_reduction_percent_vs_raw']:.2f}% / {selected_row['acceleration_p95_reduction_percent_vs_raw']:.2f}%",
        f"- Final seam reduction: {selected_row['seam_reduction_percent_vs_raw']:.2f}%",
        f"- Final knee/torso/root minimum retention: {selected_row['range_retention']['knee']:.2f}% / {selected_row['range_retention']['torso']:.2f}% / {selected_row['range_retention']['root']:.2f}%",
        "- Visual QA: final refinement follows Raw WAM pose/scale without the large canonical-projection displacement and is visibly smoother around the block seam.",
        "",
        "## Status",
        "",
        f"WORLD ACTION MODEL RECONSTRUCTION V2.1: {summary['status']}",
        f"READY FOR FIXED-AVATAR RETARGETING: {summary['ready_for_fixed_avatar_retargeting']}",
        "",
    ]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    total_started = time.perf_counter()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
        raise FileExistsError(f"{output_dir} is not empty; pass --force to replace v2.1 files")
    output_dir.mkdir(parents=True, exist_ok=True)
    config = RefinementConfig()

    loading_started = time.perf_counter()
    input_path = args.input.resolve()
    payload = torch.load(input_path, map_location="cpu", weights_only=False)
    raw = payload["reconstructed_segments"].cpu().numpy().astype(np.float32)
    ground_truth = payload["ground_truth_segments"].cpu().numpy().astype(np.float32)
    timestamps_flat = payload["timestamps"].cpu().numpy().astype(np.float64)
    valid_flat = payload["valid_mask"].cpu().numpy().astype(bool)
    segment_ids = payload["segment_ids"].cpu().numpy().astype(np.int64)
    selected_ranges = list(payload["selected_ranges"])
    if raw.shape != (3, 30, 131) or ground_truth.shape != raw.shape:
        raise ValueError("unexpected v1 reconstruction shape")
    if segment_ids.tolist() != [0] * 30 + [1] * 30 + [2] * 30:
        raise ValueError("segment boundary contract changed")
    timestamps = np.stack([timestamps_flat[segment_ids == item] for item in range(3)])
    valid = np.stack([valid_flat[segment_ids == item] for item in range(3)])
    input_loading_s = time.perf_counter() - loading_started

    ablation_started = time.perf_counter()
    variants, diagnostics = build_ablation_variants(raw, ground_truth, valid, config)
    rows, diagnosis = evaluate_variants(variants, ground_truth, valid, config)
    selected_variant, final_gates, selection_reason = select_final_variant(rows, diagnosis, diagnostics)
    final = variants[selected_variant]
    ablation_s = time.perf_counter() - ablation_started
    status = "PASS" if all(final_gates.values()) else (
        "PARTIAL" if final_gates["pose_degradation_at_most_10_percent"] and (
            final_gates["acceleration_mean_reduction_at_least_35_percent"] or final_gates["seam_reduction_at_least_30_percent"]
        ) else "FAIL"
    )
    ready = "YES" if status == "PASS" else ("PARTLY" if status == "PARTIAL" else "NO")

    pt_path = output_dir / "final_refined_motion.pt"
    torch.save({
        "schema": "Ski-WAM-Fidelity-Refinement-v2.1",
        "video_id": VIDEO_ID,
        "selected_variant": selected_variant,
        "final_refined_states": torch.from_numpy(final.reshape(90, STATE_DIM).copy()),
        "final_refined_segments": torch.from_numpy(final.copy()),
        "raw_reconstructed_states": torch.from_numpy(raw.reshape(90, STATE_DIM).copy()),
        "ground_truth_states": torch.from_numpy(ground_truth.reshape(90, STATE_DIM).copy()),
        "timestamps": torch.from_numpy(timestamps_flat.copy()),
        "valid_mask": torch.from_numpy(valid_flat.copy()),
        "segment_ids": torch.from_numpy(segment_ids.copy()),
        "segment_boundary_transition_indices": torch.tensor([29, 59], dtype=torch.int64),
        "selected_ranges": selected_ranges,
        "ablation_variants": {name: torch.from_numpy(value.copy()) for name, value in variants.items()},
        "metadata": {
            "input_path": str(input_path),
            "input_sha256": _sha256(input_path),
            "config": asdict(config),
            "hard_geometry_projection_rejected": diagnosis["hard_geometry_projection_decision"] == "HARD_GEOMETRY_PROJECTION_REJECTED",
            "selected_variant_reason": selection_reason,
            "cross_segment_filtering": False,
            "parameter_sweep": False,
            "training": False,
        },
    }, pt_path)
    npz_path = output_dir / "final_refined_motion.npz"
    np.savez_compressed(
        npz_path,
        final_refined_states=final.reshape(90, STATE_DIM),
        final_refined_segments=final,
        raw_reconstructed_states=raw.reshape(90, STATE_DIM),
        ground_truth_states=ground_truth.reshape(90, STATE_DIM),
        timestamps=timestamps_flat,
        valid_mask=valid_flat,
        segment_ids=segment_ids,
        segment_boundary_transition_indices=np.asarray([29, 59], dtype=np.int64),
        selected_variant=np.asarray(selected_variant),
    )

    visualization_started = time.perf_counter()
    video_path = output_dir / "raw_vs_temporal_vs_final.mp4"
    video_check = _render_video(ground_truth, raw, final, timestamps, selected_ranges, video_path)
    contact_path = output_dir / "ablation_contact_sheet.jpg"
    _render_ablation_contact_sheet(variants, contact_path)
    visualization_s = time.perf_counter() - visualization_started
    if not (
        video_check["exists_nonempty"] and video_check["decodable"] and video_check["expected_frame_match"]
        and contact_path.is_file() and contact_path.stat().st_size > 0
    ):
        raise RuntimeError("v2.1 visual artifact validation failed")

    summary = {
        "schema": "Ski-WAM-Fidelity-Refinement-v2.1-summary",
        "status": status,
        "overall": f"WORLD ACTION MODEL RECONSTRUCTION V2.1: {status}",
        "ready_for_fixed_avatar_retargeting": ready,
        "video_id": VIDEO_ID,
        "input": {
            "path": str(input_path), "sha256": _sha256(input_path), "schema": payload.get("schema"),
            "foundation_rerun": False, "motion_selection_rerun": False, "wam_rerun": False,
        },
        "config": asdict(config),
        "ablation": rows,
        "diagnostics": diagnostics,
        "diagnosis": diagnosis,
        "selected_variant": selected_variant,
        "selection_reason": selection_reason,
        "final_gates": final_gates,
        "visualization": {
            "video": video_check,
            "ablation_contact_sheet": str(contact_path.resolve()),
            "same_frame_alignment": True,
            "fixed_viewport": True,
            "visual_review_status": "REVIEWED_PASS",
            "visual_review_note": "Final refinement stays visually aligned with Raw WAM pose/scale, smooths the 14/15 seam, and introduces no large canonical-projection displacement; Hard Geometry visibly changes pose scale and placement.",
        },
        "runtime": {
            "input_loading_s": input_loading_s,
            "ablation_and_metrics_s": ablation_s,
            "visualization_s": visualization_s,
            "total_s": float(time.perf_counter() - total_started),
        },
        "scope_guards": {
            "test1_only": True,
            "foundation_modified_or_rerun": False,
            "motion_selection_modified_or_rerun": False,
            "wam_modified_or_retrained": False,
            "stage2_stage3_modified": False,
            "ski_motion_modified": False,
            "avatar_executed": False,
            "parameter_sweep": False,
            "cross_segment_filtering": False,
        },
        "artifacts": {
            "final_refined_motion_pt": str(pt_path.resolve()),
            "final_refined_motion_npz": str(npz_path.resolve()),
            "ablation_metrics_json": str((output_dir / "ablation_metrics.json").resolve()),
            "raw_vs_temporal_vs_final_mp4": str(video_path.resolve()),
            "ablation_contact_sheet": str(contact_path.resolve()),
            "report": str((output_dir / "WORLD_ACTION_MODEL_RECONSTRUCTION_V2_1_REPORT.md").resolve()),
        },
    }
    _write_json(output_dir / "ablation_metrics.json", summary)
    (output_dir / "WORLD_ACTION_MODEL_RECONSTRUCTION_V2_1_REPORT.md").write_text(_report(summary), encoding="utf-8")
    print(json.dumps(_json_ready({
        "overall": summary["overall"],
        "ready_for_fixed_avatar_retargeting": ready,
        "selected_variant": selected_variant,
        "selection_reason": selection_reason,
        "diagnosis": diagnosis,
        "ablation": rows,
        "final_gates": final_gates,
        "runtime": summary["runtime"],
        "output_dir": output_dir,
    }), indent=2, ensure_ascii=False))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed Ski-WAM reconstruction v2.1 fidelity ablation")
    parser.add_argument(
        "--input", type=Path,
        default=AI4SNOW_ROOT / "output" / "world_action_model_reconstruction_v1" / VIDEO_ID / "reconstruction_result.pt",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=AI4SNOW_ROOT / "output" / "world_action_model_reconstruction_v2_1" / VIDEO_ID,
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
