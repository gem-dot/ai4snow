#!/usr/bin/env python3
"""Build one fixed AI4Snow Avatar and drive it with Stage3A/Stage3B motion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time


MODULE_DIR = Path(__file__).resolve().parent
AI4SNOW_DIR = MODULE_DIR.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from motion_loader import load_motion, validate_compatible
from rig_adapter import write_mapping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-a", type=Path, default=AI4SNOW_DIR / "stage3A/output/test1/avatar_motion.npz")
    parser.add_argument("--motion-b", type=Path, default=AI4SNOW_DIR / "stage3B/output/test1/avatar_motion.npz")
    parser.add_argument("--output-root", type=Path, default=MODULE_DIR / "output/test1")
    parser.add_argument("--model-path", type=Path, default=MODULE_DIR / "model/avatar_model.blend")
    parser.add_argument("--mode", choices=("preview", "full"), default="preview")
    parser.add_argument("--preview-start", type=float, default=2.30,
                        help="common segment start; 2.3s begins a clear A/B turning interval")
    parser.add_argument("--preview-duration", type=float, default=6.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--no-render", action="store_true", help="build and animate without MP4 rendering")
    return parser.parse_args()


def _report_text(metadata: dict[str, object]) -> str:
    a = metadata["motions"]["A"]
    b = metadata["motions"]["B"]
    timings = metadata["timings_seconds"]
    outputs = metadata["outputs"]
    return f"""# AI4Snow Stage4 Round1 Render Report

## Avatar

- Model: **AI4Snow Procedural Athletic Mannequin v1**.
- Source: generated locally by `blender/build_avatar.py`; no downloaded or third-party human model is embedded.
- License: no separate third-party model license applies; the generated asset follows this project's repository licensing.
- Construction: one fixed volumetric mesh made from anatomical lofts, tapered rounded limb volumes, hands, feet, torso, pelvis, neck, and head.
- Skinning: explicit armature vertex groups; no source-dependent body proportion or bone length is used.
- Fixed render state: 45-degree front-side orthographic camera, three area lights, graphite matte-metal material, dark neutral ground/background.

## Rig

- Armature: `AI4Snow_Rig`, 18 bones including non-deforming `root` and 17 mapped humanoid bones.
- Rest pose: fixed neutral T-pose, Blender Z-up, subject-forward `-Y`.
- Mapping: one centralized mapping in `rig_adapter.py`, exported to `rig_mapping.json`.
- Hierarchy: root/pelvis/spine/chest/neck/head; chest branches to both arms; pelvis branches to both legs.

## Motion

- Input: normalized Hamilton quaternions in `[w,x,y,z]`, parent-relative.
- Coordinate conversion: Stage3 `(+X right,+Y up,+Z forward)` to Blender `(+X right,+Z up,-Y forward)`.
- Rest-basis correction: `R_basis = B_avatar^-1 C R_stage C^-1 B_avatar`; rotations are not copied directly into pose bones.
- Quaternion sign continuity is enforced before and after resampling/basis conversion.
- Swing-only policy: unobserved axial twist remains at neutral rest twist, including wrist/ankle terminal bones.
- Root translation: fixed at the Avatar origin for Round1; source translations are not interpreted as a world snow trajectory.

## A

- Source: `{a['source']}` (`{a['model_source']}`).
- Applied/rendered: {a['frames']} frames at {metadata['fps']:.3f} FPS, {a['duration_seconds']:.3f} s.
- Visual QA: **pending manual review of exported MP4 and QA stills**.

## B

- Source: `{b['source']}` (`{b['model_source']}`).
- Applied/rendered: {b['frames']} frames at {metadata['fps']:.3f} FPS, {b['duration_seconds']:.3f} s.
- Visual QA: **pending manual review of exported MP4 and QA stills**.

## Visual Comparison

Pending visual inspection. No Stage3 scalar metric is used to decide naturalness.

## Problems

- Twist: Stage3 swing-only retarget cannot observe axial twist; Avatar rest twist is retained.
- Root: global translation is unavailable and therefore fixed; root yaw/tilt quality remains source-dependent.
- Ankle/wrist: terminal joint orientation carries neutral twist and may not reproduce fine articulation.
- Shoulder: the H36M-style shoulder chain has no clavicle/scapula DOF, so extreme elevation can look rigid.

## Performance

```text
Avatar setup:       {timings['avatar_setup']:.3f} s
Motion application: {timings['motion_application']:.3f} s
Render:             {timings['render']:.3f} s
Total:              {timings['total']:.3f} s
```

Motion processing is reported separately from image rendering.

## Outputs

- Avatar blend: `{outputs['blend']}`
- Rig mapping: `{outputs['mapping']}`
- A MP4: `{outputs['A']}`
- B MP4: `{outputs['B']}`

## Conclusion

```text
STAGE4 ROUND1 STATUS:
PENDING_VISUAL_QA
```
"""


def main() -> int:
    args = parse_args()
    if args.resolution < 256 or args.resolution > 2160:
        raise ValueError("resolution must be between 256 and 2160")
    total_started = time.perf_counter()
    load_started = time.perf_counter()
    motion_a = load_motion(args.motion_a)
    motion_b = load_motion(args.motion_b)
    validate_compatible(motion_a, motion_b)
    if args.mode == "preview":
        motion_a = motion_a.sample(args.preview_start, args.preview_duration, args.fps)
        motion_b = motion_b.sample(args.preview_start, args.preview_duration, args.fps)
        filename = "avatar_preview.mp4"
    else:
        common_duration = min(motion_a.duration, motion_b.duration)
        motion_a = motion_a.sample(0.0, common_duration, args.fps)
        motion_b = motion_b.sample(0.0, common_duration, args.fps)
        filename = "avatar.mp4"
    load_elapsed = time.perf_counter() - load_started

    try:
        import bpy
    except ImportError as error:
        raise RuntimeError(
            "Blender Python module unavailable. Install the pinned runtime with: "
            "python -m pip install bpy==4.5.12"
        ) from error
    from blender.apply_motion import apply_motion
    from blender.build_avatar import build_avatar_scene
    from blender.render import render_animation, render_qa_frames

    setup_started = time.perf_counter()
    rig, _mannequin, hierarchy = build_avatar_scene()
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    mapping_path = args.output_root / "rig_mapping.json"
    write_mapping(mapping_path, hierarchy)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.model_path.resolve()))
    setup_elapsed = time.perf_counter() - setup_started

    apply_elapsed = 0.0
    render_elapsed = 0.0
    motion_metadata = {}
    output_paths = {}
    for label, clip in (("A", motion_a), ("B", motion_b)):
        directory = args.output_root / label
        directory.mkdir(parents=True, exist_ok=True)
        apply_started = time.perf_counter()
        applied = apply_motion(rig, clip, args.fps, f"AI4Snow_{label}_{args.mode}")
        apply_elapsed += time.perf_counter() - apply_started
        output = directory / filename
        if not args.no_render:
            render_elapsed += render_animation(output, args.resolution)
            render_qa_frames(directory)
        output_paths[label] = str(output.resolve()) if not args.no_render else "not rendered (--no-render)"
        motion_metadata[label] = {
            **applied,
            "source": str(clip.source_path),
            "model_source": clip.model_source,
        }

    total_elapsed = time.perf_counter() - total_started
    metadata = {
        "schema": "AI4SnowStage4Round1Report-v1",
        "mode": args.mode,
        "segment_start_seconds": args.preview_start if args.mode == "preview" else 0.0,
        "fps": args.fps,
        "resolution": [args.resolution, args.resolution],
        "runtime": {"bpy": bpy.app.version_string, "python": platform.python_version()},
        "motions": motion_metadata,
        "timings_seconds": {
            "motion_loading_resampling": load_elapsed,
            "avatar_setup": setup_elapsed,
            "motion_application": apply_elapsed,
            "render": render_elapsed,
            "total": total_elapsed,
        },
        "outputs": {
            "blend": str(args.model_path.resolve()),
            "mapping": str(mapping_path.resolve()),
            **output_paths,
        },
    }
    (args.output_root / "render_report.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (args.output_root / "render_report.md").write_text(_report_text(metadata), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

