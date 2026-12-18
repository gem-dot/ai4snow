"""Apply one validated Stage3 motion to the fixed Blender armature."""

from __future__ import annotations

import bpy
import numpy as np
from mathutils import Quaternion

from motion_loader import MotionClip, JOINT_NAMES
from rig_adapter import RIG_MAPPING, basis_correct_quaternion


def _continuous(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    for frame in range(1, len(result)):
        if float(np.dot(result[frame - 1], result[frame])) < 0.0:
            result[frame] *= -1.0
    return result


def clear_motion(rig: bpy.types.Object) -> None:
    if rig.animation_data:
        rig.animation_data_clear()
    for pose_bone in rig.pose.bones:
        pose_bone.rotation_mode = "QUATERNION"
        pose_bone.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pose_bone.location = (0.0, 0.0, 0.0)
        pose_bone.scale = (1.0, 1.0, 1.0)


def apply_motion(rig: bpy.types.Object, clip: MotionClip, fps: float, action_name: str) -> dict[str, float | int | str]:
    clear_motion(rig)
    scene = bpy.context.scene
    scene.render.fps = int(round(fps))
    scene.render.fps_base = int(round(fps)) / fps
    scene.frame_start = 1
    scene.frame_end = clip.frame_count
    scene.frame_preview_start = 1
    scene.frame_preview_end = clip.frame_count
    action = bpy.data.actions.new(action_name)
    rig.animation_data_create()
    rig.animation_data.action = action

    source = {"root": clip.root_rotation, **{name: clip.rotations[name] for name in JOINT_NAMES}}
    converted: dict[str, np.ndarray] = {}
    for source_name, values in source.items():
        avatar_name = RIG_MAPPING[source_name]
        rest_basis = np.asarray(rig.data.bones[avatar_name].matrix_local.to_3x3(), dtype=np.float64)
        converted[avatar_name] = _continuous(np.stack([
            basis_correct_quaternion(quaternion, rest_basis) for quaternion in values
        ]))

    # Keying rotation_basis (exposed as rotation_quaternion) after explicit rest-basis
    # conjugation makes identity equal the Avatar rest pose. Root position remains fixed.
    for frame_index in range(clip.frame_count):
        blender_frame = frame_index + 1
        for bone_name, quaternions in converted.items():
            pose_bone = rig.pose.bones[bone_name]
            pose_bone.rotation_quaternion = Quaternion(tuple(quaternions[frame_index]))
            pose_bone.keyframe_insert("rotation_quaternion", frame=blender_frame, group=bone_name)
        rig.pose.bones["root"].location = (0.0, 0.0, 0.0)
        rig.pose.bones["root"].keyframe_insert("location", frame=blender_frame, group="root")

    for fcurve in action.fcurves:
        for point in fcurve.keyframe_points:
            point.interpolation = "LINEAR"
    scene.frame_set(1)
    return {
        "frames": clip.frame_count,
        "fps": fps,
        "duration_seconds": clip.frame_count / fps,
        "action": action_name,
        "root_translation_policy": "fixed at origin",
    }

