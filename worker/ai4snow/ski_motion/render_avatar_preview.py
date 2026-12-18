#!/usr/bin/env python3
"""Thin low-cost renderer for one Round2 motion; existing Avatar A/B code is untouched."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


MODULE_DIR = Path(__file__).resolve().parent
AVATAR_DIR = MODULE_DIR.parent / "avatar"
if str(AVATAR_DIR) not in sys.path:
    sys.path.insert(0, str(AVATAR_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=320)
    parser.add_argument("--fps", type=float, default=30.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    total_started = time.perf_counter()
    try:
        import bpy
        from mathutils import Quaternion
    except ImportError as error:
        raise RuntimeError("bpy is required; use the dedicated ai4snow-avatar Python environment") from error
    from blender.apply_motion import clear_motion
    from blender.build_avatar import build_avatar_scene
    from motion_loader import JOINT_NAMES, load_motion
    from rig_adapter import RIG_MAPPING, basis_correct_quaternion, stage_vector_to_blender

    load_started = time.perf_counter()
    clip = load_motion(args.motion)
    with np.load(args.motion, allow_pickle=False) as archive:
        relative = np.asarray(archive.get("root_relative_joints_3d", archive["clean_joints_3d"]), dtype=np.float32)
    load_seconds = time.perf_counter() - load_started
    setup_started = time.perf_counter()
    rig, _mannequin, _hierarchy = build_avatar_scene()
    clear_motion(rig)
    scene = bpy.context.scene
    scene.frame_start = 1; scene.frame_end = clip.frame_count
    scene.frame_preview_start = 1; scene.frame_preview_end = clip.frame_count
    scene.render.fps = int(round(args.fps)); scene.render.fps_base = int(round(args.fps)) / args.fps
    scene.camera.data.ortho_scale = 2.55
    torso = np.linalg.norm(relative[:, 8] - relative[:, 0], axis=-1)
    translation_scale = 0.37 / max(float(np.median(torso)), 1e-6)
    source = {"root": clip.root_rotation, **{name: clip.rotations[name] for name in JOINT_NAMES}}
    converted = {}
    for source_name, values in source.items():
        avatar_name = RIG_MAPPING[source_name]
        rest_basis = np.asarray(rig.data.bones[avatar_name].matrix_local.to_3x3(), dtype=np.float64)
        converted[avatar_name] = np.stack([basis_correct_quaternion(value, rest_basis) for value in values])
        for frame in range(1, len(values)):
            if np.dot(converted[avatar_name][frame - 1], converted[avatar_name][frame]) < 0:
                converted[avatar_name][frame] *= -1
    action = bpy.data.actions.new("AI4Snow_Stage5_Round2_Preview")
    rig.animation_data_create(); rig.animation_data.action = action
    for frame_index in range(clip.frame_count):
        frame = frame_index + 1
        for bone_name, values in converted.items():
            pose_bone = rig.pose.bones[bone_name]
            pose_bone.rotation_quaternion = Quaternion(tuple(values[frame_index]))
            pose_bone.keyframe_insert("rotation_quaternion", frame=frame, group=bone_name)
        translation = stage_vector_to_blender(clip.root_translation[frame_index]) * translation_scale
        rig.location = tuple(translation)
        rig.keyframe_insert("location", frame=frame, group="relative_root_motion")
    for fcurve in action.fcurves:
        for point in fcurve.keyframe_points:
            point.interpolation = "LINEAR"
    scene.frame_set(1)
    setup_seconds = time.perf_counter() - setup_started

    render_started = time.perf_counter()
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True
    scene.render.resolution_x = args.resolution; scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"; scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"; scene.render.ffmpeg.ffmpeg_preset = "REALTIME"
    scene.render.ffmpeg.audio_codec = "NONE"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(args.output.resolve())
    bpy.ops.render.render(animation=True)
    render_seconds = time.perf_counter() - render_started
    if not args.output.is_file() or args.output.stat().st_size < 1024:
        raise RuntimeError("Blender Workbench did not create a valid preview")
    metadata = {
        "schema": "AI4SnowStage5Round2AvatarPreview-v1", "motion": str(args.motion.resolve()),
        "output": str(args.output.resolve()), "frames": clip.frame_count, "fps": args.fps,
        "resolution": [args.resolution, args.resolution], "engine": "BLENDER_WORKBENCH",
        "translation_scale": translation_scale,
        "timings_seconds": {"load": load_seconds, "setup_and_apply": setup_seconds,
                            "render": render_seconds, "total": time.perf_counter() - total_started},
    }
    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

