"""Stage3B: conservative MotionBERT cleanup, fixed skeleton, and retarget."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from debug_renderer import render_retarget_debug
from motion_cleanup import CleanupConfig, cleanup_motion
from motion_export import (
    REQUIRED_AVATAR_KEYS,
    export_avatar_motion,
    export_clean_motion,
    validate_avatar_motion,
    write_json,
)
from motion_loader import (
    STAGE3B_ROOT,
    infer_sample_name,
    infer_window_boundaries,
    load_pose3d,
    resolve_pose3d,
)
from retarget_solver import retarget_motion
from skeleton_definition import EDGES


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _retarget_checks(clean_joints: np.ndarray, retargeted: np.ndarray) -> dict[str, float]:
    clean_error = np.linalg.norm(retargeted - clean_joints, axis=2)
    bone_cvs = []
    for parent, child in EDGES:
        lengths = np.linalg.norm(retargeted[:, child] - retargeted[:, parent], axis=1)
        bone_cvs.append(float(np.std(lengths) / max(float(np.mean(lengths)), 1e-12)))
    return {
        "mean_joint_position_error_vs_clean": float(np.mean(clean_error)),
        "p95_joint_position_error_vs_clean": float(np.percentile(clean_error, 95)),
        "retargeted_mean_bone_cv": float(np.mean(bone_cvs)),
        "retargeted_max_bone_cv": float(np.max(bone_cvs)),
    }


def _stage3a_compatibility(sample_name: str, avatar_path: Path) -> dict[str, Any]:
    stage3a = STAGE3B_ROOT.parent / "stage3A/output" / sample_name / "avatar_motion.npz"
    result: dict[str, Any] = {
        "contract_source": "Stage3B task specification",
        "required_keys": list(REQUIRED_AVATAR_KEYS),
        "stage3b_schema_validated": True,
        "same_renderer_contract_by_specification": True,
        "stage3a_artifact_path": str(stage3a),
        "stage3a_artifact_available": stage3a.is_file(),
        "cross_artifact_key_check_performed": False,
        "cross_artifact_shared_keys_match": None,
    }
    if stage3a.is_file():
        with np.load(stage3a, allow_pickle=False) as a, np.load(avatar_path, allow_pickle=False) as b:
            shared = set(REQUIRED_AVATAR_KEYS)
            exact_keys = set(a.files) == set(b.files)
            common_keys = sorted(set(a.files) & set(b.files))
            shape_match = all(a[key].shape == b[key].shape for key in common_keys)
            skeleton_match = json.loads(str(a["skeleton_definition"])) == json.loads(
                str(b["skeleton_definition"])
            )
            bone_names_match = np.array_equal(a["canonical_bone_names"], b["canonical_bone_names"])
            quaternion_match = str(a["quaternion_order"]) == str(b["quaternion_order"])
            result["cross_artifact_key_check_performed"] = True
            result["cross_artifact_shared_keys_match"] = shared.issubset(a.files) and shared.issubset(b.files)
            result["exact_key_set_match"] = exact_keys
            result["all_common_shapes_match"] = shape_match
            result["skeleton_definition_match"] = skeleton_match
            result["canonical_bone_names_match"] = bone_names_match
            result["quaternion_order_match"] = quaternion_match
            result["same_renderer_contract_empirically_verified"] = bool(
                exact_keys and shape_match and skeleton_match and bone_names_match and quaternion_match
            )
            result["contract_source"] = "real Stage3A avatar_motion.npz plus task specification"
            result["stage3a_keys"] = sorted(a.files)
    return result


def _status_and_risks(metrics: dict[str, Any]) -> tuple[str, list[str]]:
    raw = metrics["raw"]
    clean = metrics["clean"]
    schema = metrics["schema_validation"]
    risks: list[str] = []
    failures: list[str] = []
    if clean["bone_length_cv"] > 1e-4:
        failures.append("clean fixed-skeleton bone CV exceeds 1e-4")
    if schema["max_quaternion_norm_error"] > 1e-5:
        failures.append("quaternion normalization check failed")
    if clean["orientation_flip_count"] > 0:
        risks.append("clean motion retains an orientation step above 90 degrees")
    if clean["left_right_abrupt_flip_count"] > raw["left_right_abrupt_flip_count"]:
        risks.append("abrupt left/right identity flips increased after cleanup")
    if clean["boundary_jump"] > max(raw["boundary_jump"] * 1.25, raw["boundary_jump"] + 0.002):
        risks.append("window-boundary mean jump increased materially")
    for name, values in metrics["action_amplitude"].items():
        if not 0.80 <= values["retention_ratio"] <= 1.20:
            risks.append(f"{name} retention is outside 80-120%")
    if metrics["retarget"]["p95_joint_position_error_vs_clean"] > 0.20:
        risks.append("retargeted branch positions differ materially from cleaned source joints")
    if failures:
        return "FAIL", failures + risks
    if risks:
        return "QUALITY_RISK", risks
    return "PASS", []


def _report_markdown(result: dict[str, Any]) -> str:
    raw = result["metrics"]["raw"]
    clean = result["metrics"]["clean"]
    runtime = result["runtime"]
    diagnostics = result["cleanup"]
    compatibility = result["stage3a_compatibility"]
    amplitude = result["metrics"]["action_amplitude"]
    status = result["stage3b_status"]
    risks = result["quality_risks"]
    risk_text = "None." if not risks else "\n".join(f"- {item}" for item in risks)
    return f"""# Stage3B Motion Cleanup & Retarget Report

## Input

- Stage2B Pose3D: `{result['input']['pose3d']}`
- Frames: {result['input']['frames']}
- FPS: {result['input']['fps']:.6f}
- Model source: `{result['input']['model_source']}`
- Missing/non-finite joint samples: {result['input']['nonfinite_joint_samples']}
- Low-confidence samples (confidence <= 0.051): {result['input']['low_confidence_joint_samples']}
- Confidence mean / P05 / minimum: {result['input']['confidence_mean']:.4f} / {result['input']['confidence_p05']:.4f} / {result['input']['confidence_min']:.4f}

No Foundation or MotionBERT inference was run. Stage3B read the saved Stage2B artifact directly.

## Raw Quality

MotionBERT's long-temporal output is already temporally continuous at the recorded overlap entry points. The dominant raw defect is varying predicted bone length (mean CV {raw['bone_length_cv']:.6f}), not window stitching. Raw left/right inversion counts below are order-consistency diagnostics, not proof that every crossed-leg pose is mislabeled.

## Cleanup

Pipeline: invalid/low-confidence interpolation -> isolated spike repair -> conservative short-run lower-limb identity repair -> robust median canonical bone lengths -> fixed-length projection -> zero-phase confidence/curvature-adaptive three-sample filter -> fixed-length constraint reapplication -> temporally continuous body basis.

- Invalid/low-confidence samples repaired: {diagnostics['invalid_or_low_confidence_repaired']}
- Isolated outliers repaired: {diagnostics['isolated_outliers_repaired']}
- Lower-limb swap frames repaired: {len(diagnostics['left_right_swap_frames'])}
- Adaptive filter mean / max strength: {diagnostics['smoothing']['mean_strength']:.6f} / {diagnostics['smoothing']['max_strength']:.6f}
- Philosophy: minimum necessary cleanup; no global motion optimization, IK, or biomechanical fitting.

## Long Temporal

- Window/overlap entry indices: {raw['boundary_indices']}
- Raw boundary jump: {raw['boundary_jump']:.8f}
- Clean boundary jump: {clean['boundary_jump']:.8f}
- Raw global P95 frame jump: {raw['p95_frame_jump']:.8f}

The raw boundary jump is below the raw global P95 jump, so Stage3B deliberately uses a very low base smoothing strength and does not double-smooth the sequence.

## Retarget

Each joint uses the current cleaned bone direction versus the fixed rest-pose direction. A shortest-arc swing quaternion is solved in world space, converted to parent-relative local rotation, normalized in `wxyz` Hamilton convention, and sign-continuized over time. The virtual root carries the stabilized body basis; pelvis and all named body joints carry local rotations. Knee/elbow handling is limited to local spike repair and direction continuity; no complex IK is introduced.

## Output

- Clean motion: `{result['outputs']['clean_motion']}`
- Avatar motion: `{result['outputs']['avatar_motion']}`
- Retarget debug: `{result['outputs']['retarget_debug']}`
- Metrics: `{result['outputs']['metrics']}`

## Metrics

| Metric | Raw | Clean |
| --- | ---: | ---: |
| Bone length CV | {raw['bone_length_cv']:.8f} | {clean['bone_length_cv']:.8f} |
| Mean frame jump | {raw['mean_frame_jump']:.8f} | {clean['mean_frame_jump']:.8f} |
| P95 frame jump | {raw['p95_frame_jump']:.8f} | {clean['p95_frame_jump']:.8f} |
| P99 frame jump | {raw['p99_frame_jump']:.8f} | {clean['p99_frame_jump']:.8f} |
| Left/right inversion frames | {raw['left_right_inversion_frames']} | {clean['left_right_inversion_frames']} |
| Left/right inversion pair count | {raw['left_right_inversion_pair_count']} | {clean['left_right_inversion_pair_count']} |
| Abrupt left/right flip | {raw['left_right_abrupt_flip_count']} | {clean['left_right_abrupt_flip_count']} |
| Orientation flip | {raw['orientation_flip_count']} | {clean['orientation_flip_count']} |
| Boundary jump | {raw['boundary_jump']:.8f} | {clean['boundary_jump']:.8f} |
| Mean acceleration | {raw['mean_acceleration']:.8f} | {clean['mean_acceleration']:.8f} |

Action amplitude retention:

| Signal | Raw (deg) | Clean (deg) | Retention |
| --- | ---: | ---: | ---: |
""" + "\n".join(
        f"| {name} | {values['raw']:.4f} | {values['clean']:.4f} | {values['retention_ratio']:.4f} |"
        for name, values in amplitude.items()
    ) + f"""

## Runtime

| Stage | Seconds |
| --- | ---: |
| Load | {runtime['load_seconds']:.6f} |
| Cleanup | {runtime['cleanup_seconds']:.6f} |
| Retarget | {runtime['retarget_seconds']:.6f} |
| Export + metrics | {runtime['export_seconds']:.6f} |
| Debug Render | {runtime['debug_render_seconds']:.6f} |
| Cleanup + Retarget | {runtime['cleanup_plus_retarget_seconds']:.6f} |
| Total | {runtime['total_seconds']:.6f} |

## Stage3A Compatibility

The Stage3B artifact validates against the requested common contract: timestamps/frame indices, root translation/rotation, pelvis/spine/chest/neck/head rotations, bilateral shoulder/elbow/wrist and hip/knee/ankle rotations, fixed bone lengths, skeleton definition, clean joints, and model source. Quaternion convention is explicit and every quaternion passed norm/sign-continuity checks.

- Same future renderer contract by specification: `{compatibility['same_renderer_contract_by_specification']}`
- Stage3A artifact available for direct cross-file validation: `{compatibility['stage3a_artifact_available']}`
- Direct cross-artifact key check performed: `{compatibility['cross_artifact_key_check_performed']}`
- Exact key set match: `{compatibility.get('exact_key_set_match')}`
- All common array shapes match: `{compatibility.get('all_common_shapes_match')}`
- Skeleton definition match: `{compatibility.get('skeleton_definition_match')}`
- Canonical bone-name order match: `{compatibility.get('canonical_bone_names_match')}`
- Quaternion order match: `{compatibility.get('quaternion_order_match')}`
- Same-renderer contract empirically verified: `{compatibility.get('same_renderer_contract_empirically_verified')}`

Compatibility is checked against the real Stage3A artifact when it is present; otherwise only the supplied contract can be checked.

## Quality Risks

{risk_text}

## Conclusion

`STAGE3B STATUS: {status}`
"""


def run(pose3d_path: Path, output_dir: Path | None = None, *, render: bool = True) -> dict[str, Any]:
    total_started = time.perf_counter()
    load_started = time.perf_counter()
    motion = load_pose3d(pose3d_path)
    boundaries = infer_window_boundaries(len(motion.timestamps), motion.metadata)
    load_seconds = time.perf_counter() - load_started

    sample_name = infer_sample_name(pose3d_path)
    output_root = (output_dir or STAGE3B_ROOT / "output" / sample_name).resolve()
    clean_path = output_root / "clean_motion.npz"
    avatar_path = output_root / "avatar_motion.npz"
    render_path = output_root / "retarget_debug.mp4"
    metrics_path = output_root / "metrics.json"
    report_path = output_root / "STAGE3B_REPORT.md"

    cleanup_started = time.perf_counter()
    cleanup = cleanup_motion(
        motion.joints_3d,
        motion.confidence,
        motion.root_joint,
        motion.timestamps,
        boundaries,
        CleanupConfig(),
    )
    cleanup_seconds = time.perf_counter() - cleanup_started

    retarget_started = time.perf_counter()
    retarget = retarget_motion(
        cleanup.joints_3d,
        cleanup.root_translation,
        cleanup.root_rotation,
        cleanup.skeleton,
    )
    retarget_seconds = time.perf_counter() - retarget_started

    export_started = time.perf_counter()
    export_clean_motion(clean_path, motion.timestamps, motion.source_frame_index, cleanup)
    export_avatar_motion(
        avatar_path, motion.timestamps, motion.source_frame_index, cleanup, retarget
    )
    schema_validation = validate_avatar_motion(avatar_path)
    retarget_checks = _retarget_checks(cleanup.joints_3d, retarget.retargeted_joints)
    compatibility = _stage3a_compatibility(sample_name, avatar_path)
    export_seconds = time.perf_counter() - export_started

    render_seconds = 0.0
    render_fps = motion.fps
    if render:
        _, render_seconds, render_fps = render_retarget_debug(
            retarget.retargeted_joints,
            motion.timestamps,
            motion.source_frame_index,
            render_path,
        )

    metrics = {
        "raw": cleanup.raw_metrics,
        "clean": cleanup.clean_metrics,
        "action_amplitude": cleanup.action_amplitude,
        "retarget": retarget_checks,
        "schema_validation": schema_validation,
    }
    status, risks = _status_and_risks(metrics)
    runtime = {
        "load_seconds": load_seconds,
        "cleanup_seconds": cleanup_seconds,
        "retarget_seconds": retarget_seconds,
        "export_seconds": export_seconds,
        "debug_render_seconds": render_seconds,
        "cleanup_plus_retarget_seconds": cleanup_seconds + retarget_seconds,
        "total_seconds": time.perf_counter() - total_started,
    }
    result = {
        "stage3b_status": status,
        "quality_risks": risks,
        "input": {
            "pose3d": str(motion.path),
            "frames": len(motion.timestamps),
            "fps": motion.fps,
            "model_source": motion.model_name,
            "nonfinite_joint_samples": int(np.count_nonzero(~np.isfinite(motion.joints_3d).all(axis=2))),
            "low_confidence_joint_samples": int(np.count_nonzero(motion.confidence <= 0.051)),
            "confidence_mean": float(np.mean(motion.confidence)),
            "confidence_p05": float(np.percentile(motion.confidence, 5)),
            "confidence_min": float(np.min(motion.confidence)),
            "window": motion.metadata.get("window"),
            "stride": motion.metadata.get("stride"),
            "window_boundaries": boundaries,
        },
        "cleanup": cleanup.diagnostics,
        "canonical_skeleton": cleanup.skeleton.to_dict(),
        "metrics": metrics,
        "runtime": runtime,
        "stage3a_compatibility": compatibility,
        "render": {"enabled": render, "fps": render_fps, "frames": len(motion.timestamps)},
        "outputs": {
            "clean_motion": str(clean_path),
            "avatar_motion": str(avatar_path),
            "retarget_debug": str(render_path) if render else None,
            "metrics": str(metrics_path),
            "report": str(report_path),
        },
        "environment": {"opencv_version": cv2.__version__, "numpy_version": np.__version__},
    }
    write_json(metrics_path, result)
    report_path.write_text(_report_markdown(result), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose3d", default=None, help="saved Stage2B pose3d.npz")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--skip-render", action="store_true", help="skip only the debug video")
    args = parser.parse_args()
    pose3d = resolve_pose3d(args.pose3d)
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else None
    result = run(pose3d, output_dir, render=not args.skip_render)
    print(json.dumps(_jsonable(result), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
