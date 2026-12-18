"""Build the fixed, procedural AI4Snow athletic mannequin and armature."""

from __future__ import annotations

import math
from dataclasses import dataclass

import bpy
from mathutils import Vector


ARMATURE_NAME = "AI4Snow_Rig"
MESH_NAME = "AI4Snow_Mannequin"


JOINTS = {
    "pelvis": (0.0, 0.0, 1.02),
    "spine": (0.0, 0.0, 1.18),
    "chest": (0.0, 0.0, 1.39),
    "neck": (0.0, 0.0, 1.56),
    "head": (0.0, -0.005, 1.69),
    "left_shoulder": (-0.235, 0.0, 1.45),
    "left_elbow": (-0.53, 0.0, 1.38),
    "left_wrist": (-0.79, 0.0, 1.34),
    "left_hand": (-0.94, -0.005, 1.32),
    "right_shoulder": (0.235, 0.0, 1.45),
    "right_elbow": (0.53, 0.0, 1.38),
    "right_wrist": (0.79, 0.0, 1.34),
    "right_hand": (0.94, -0.005, 1.32),
    "left_hip": (-0.13, 0.0, 0.98),
    "left_knee": (-0.13, -0.005, 0.56),
    "left_ankle": (-0.13, 0.0, 0.15),
    "left_toe": (-0.13, -0.25, 0.10),
    "right_hip": (0.13, 0.0, 0.98),
    "right_knee": (0.13, -0.005, 0.56),
    "right_ankle": (0.13, 0.0, 0.15),
    "right_toe": (0.13, -0.25, 0.10),
}


BONE_SPECS = (
    ("root", "pelvis", None, (0.0, 0.0, 1.14)),
    ("pelvis", "pelvis", "root", "spine"),
    ("spine", "spine", "pelvis", "chest"),
    ("chest", "chest", "spine", "neck"),
    ("neck", "neck", "chest", "head"),
    ("head", "head", "neck", (0.0, -0.005, 1.88)),
    ("left_shoulder", "left_shoulder", "chest", "left_elbow"),
    ("left_elbow", "left_elbow", "left_shoulder", "left_wrist"),
    ("left_wrist", "left_wrist", "left_elbow", "left_hand"),
    ("right_shoulder", "right_shoulder", "chest", "right_elbow"),
    ("right_elbow", "right_elbow", "right_shoulder", "right_wrist"),
    ("right_wrist", "right_wrist", "right_elbow", "right_hand"),
    ("left_hip", "left_hip", "pelvis", "left_knee"),
    ("left_knee", "left_knee", "left_hip", "left_ankle"),
    ("left_ankle", "left_ankle", "left_knee", "left_toe"),
    ("right_hip", "right_hip", "pelvis", "right_knee"),
    ("right_knee", "right_knee", "right_hip", "right_ankle"),
    ("right_ankle", "right_ankle", "right_knee", "right_toe"),
)


@dataclass(slots=True)
class MeshAccumulator:
    vertices: list[tuple[float, float, float]]
    faces: list[tuple[int, ...]]
    weights: dict[str, list[int]]

    def add_vertex(self, coordinate: Vector, bone: str) -> int:
        index = len(self.vertices)
        self.vertices.append(tuple(coordinate))
        self.weights.setdefault(bone, []).append(index)
        return index


def _clear_scene() -> None:
    bpy.ops.object.mode_set(mode="OBJECT") if bpy.context.object and bpy.context.object.mode != "OBJECT" else None
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for collection in (bpy.data.meshes, bpy.data.armatures, bpy.data.materials,
                       bpy.data.cameras, bpy.data.lights, bpy.data.curves):
        for block in list(collection):
            if block.users == 0:
                collection.remove(block)


def _bone_point(value: str | tuple[float, float, float]) -> Vector:
    return Vector(JOINTS[value] if isinstance(value, str) else value)


def _build_armature() -> bpy.types.Object:
    data = bpy.data.armatures.new(ARMATURE_NAME)
    rig = bpy.data.objects.new(ARMATURE_NAME, data)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    created = {}
    for name, head, parent, tail in BONE_SPECS:
        bone = data.edit_bones.new(name)
        bone.head = _bone_point(head)
        bone.tail = _bone_point(tail)
        bone.roll = 0.0
        bone.use_deform = name != "root"
        if parent:
            bone.parent = created[parent]
            bone.use_connect = (bone.head - created[parent].tail).length < 1e-6
        created[name] = bone
    bpy.ops.object.mode_set(mode="POSE")
    for pose_bone in rig.pose.bones:
        pose_bone.rotation_mode = "QUATERNION"
    bpy.ops.object.mode_set(mode="OBJECT")
    rig.show_in_front = True
    rig.hide_render = True
    rig["ai4snow_schema"] = "AI4SnowAvatarRig-v1"
    rig["rest_pose"] = "fixed neutral T-pose"
    return rig


def _orthogonal_frame(start: Vector, end: Vector) -> tuple[Vector, Vector, Vector]:
    axis = (end - start).normalized()
    seed = Vector((0.0, 0.0, 1.0))
    if abs(axis.dot(seed)) > 0.9:
        seed = Vector((0.0, 1.0, 0.0))
    first = axis.cross(seed).normalized()
    second = axis.cross(first).normalized()
    return axis, first, second


def _add_tapered_capsule(
    mesh: MeshAccumulator,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    start_radius: float,
    end_radius: float,
    bone: str,
    *,
    sides: int = 12,
) -> None:
    """Add a custom rounded, tapered anatomical volume (not a debug cylinder)."""

    a, b = Vector(start), Vector(end)
    axis, first, second = _orthogonal_frame(a, b)
    length = (b - a).length
    rings: list[list[int]] = []
    profile = (
        (-0.14, 0.18), (-0.07, 0.72), (0.02, 1.00),
        (0.28, 1.00), (0.72, 1.00), (0.98, 1.00),
        (1.07, 0.72), (1.14, 0.18),
    )
    for t, radial_scale in profile:
        center = a + axis * (t * length)
        radius = (start_radius * (1.0 - min(max(t, 0.0), 1.0))
                  + end_radius * min(max(t, 0.0), 1.0)) * radial_scale
        ring = []
        for side in range(sides):
            angle = 2.0 * math.pi * side / sides
            point = center + radius * (math.cos(angle) * first + math.sin(angle) * second)
            ring.append(mesh.add_vertex(point, bone))
        rings.append(ring)
    for left, right in zip(rings[:-1], rings[1:]):
        for side in range(sides):
            mesh.faces.append((left[side], left[(side + 1) % sides],
                               right[(side + 1) % sides], right[side]))
    mesh.faces.append(tuple(reversed(rings[0])))
    mesh.faces.append(tuple(rings[-1]))


def _add_ellipsoid(
    mesh: MeshAccumulator,
    center: tuple[float, float, float],
    scale: tuple[float, float, float],
    bone: str,
    *,
    rings: int = 10,
    sides: int = 16,
) -> None:
    c = Vector(center)
    sx, sy, sz = scale
    top = mesh.add_vertex(c + Vector((0.0, 0.0, sz)), bone)
    latitude_rings: list[list[int]] = []
    for ring_index in range(1, rings):
        phi = math.pi * ring_index / rings
        ring = []
        for side in range(sides):
            theta = 2.0 * math.pi * side / sides
            ring.append(mesh.add_vertex(c + Vector((
                sx * math.sin(phi) * math.cos(theta),
                sy * math.sin(phi) * math.sin(theta),
                sz * math.cos(phi),
            )), bone))
        latitude_rings.append(ring)
    bottom = mesh.add_vertex(c - Vector((0.0, 0.0, sz)), bone)
    first = latitude_rings[0]
    last = latitude_rings[-1]
    for side in range(sides):
        mesh.faces.append((top, first[side], first[(side + 1) % sides]))
        mesh.faces.append((bottom, last[(side + 1) % sides], last[side]))
    for upper, lower in zip(latitude_rings[:-1], latitude_rings[1:]):
        for side in range(sides):
            mesh.faces.append((upper[side], lower[side], lower[(side + 1) % sides], upper[(side + 1) % sides]))


def _add_torso(mesh: MeshAccumulator) -> None:
    rings = (
        (1.05, 0.17, 0.115, "pelvis"),
        (1.14, 0.18, 0.115, "spine"),
        (1.26, 0.205, 0.125, "spine"),
        (1.38, 0.255, 0.145, "chest"),
        (1.48, 0.225, 0.13, "chest"),
        (1.53, 0.15, 0.105, "chest"),
    )
    sides = 20
    ring_indices = []
    for z, radius_x, radius_y, bone in rings:
        current = []
        for side in range(sides):
            angle = 2.0 * math.pi * side / sides
            # A subtly flatter back and fuller chest give an athletic mannequin silhouette.
            y = radius_y * math.sin(angle) - (0.012 if z > 1.32 else 0.0)
            current.append(mesh.add_vertex(Vector((radius_x * math.cos(angle), y, z)), bone))
        ring_indices.append(current)
    for lower, upper in zip(ring_indices[:-1], ring_indices[1:]):
        for side in range(sides):
            mesh.faces.append((lower[side], lower[(side + 1) % sides],
                               upper[(side + 1) % sides], upper[side]))
    mesh.faces.append(tuple(reversed(ring_indices[0])))
    mesh.faces.append(tuple(ring_indices[-1]))


def _create_material(name: str, color: tuple[float, float, float, float], metallic: float, roughness: float):
    material = bpy.data.materials.new(name)
    material.diffuse_color = color
    material.use_nodes = True
    principled = material.node_tree.nodes.get("Principled BSDF")
    principled.inputs["Base Color"].default_value = color
    principled.inputs["Metallic"].default_value = metallic
    principled.inputs["Roughness"].default_value = roughness
    return material


def _build_mesh(rig: bpy.types.Object) -> bpy.types.Object:
    parts = MeshAccumulator([], [], {})
    _add_ellipsoid(parts, (0.0, 0.0, 1.02), (0.245, 0.155, 0.18), "pelvis")
    _add_torso(parts)
    _add_tapered_capsule(parts, JOINTS["neck"], JOINTS["head"], 0.075, 0.070, "neck")
    _add_ellipsoid(parts, (0.0, -0.012, 1.74), (0.12, 0.105, 0.155), "head")
    for side in ("left", "right"):
        shoulder, elbow, wrist = (JOINTS[f"{side}_{joint}"] for joint in ("shoulder", "elbow", "wrist"))
        hand = JOINTS[f"{side}_hand"]
        hip, knee, ankle = (JOINTS[f"{side}_{joint}"] for joint in ("hip", "knee", "ankle"))
        toe = JOINTS[f"{side}_toe"]
        _add_tapered_capsule(parts, shoulder, elbow, 0.092, 0.072, f"{side}_shoulder")
        _add_tapered_capsule(parts, elbow, wrist, 0.068, 0.047, f"{side}_elbow")
        hand_center = tuple((Vector(wrist) + Vector(hand)) * 0.5)
        _add_ellipsoid(parts, hand_center, (0.10, 0.052, 0.058), f"{side}_wrist", rings=8, sides=12)
        _add_tapered_capsule(parts, hip, knee, 0.125, 0.095, f"{side}_hip")
        _add_tapered_capsule(parts, knee, ankle, 0.093, 0.063, f"{side}_knee")
        foot_center = tuple((Vector(ankle) + Vector(toe)) * 0.5 + Vector((0.0, -0.015, 0.005)))
        _add_ellipsoid(parts, foot_center, (0.085, 0.16, 0.062), f"{side}_ankle", rings=8, sides=14)

    data = bpy.data.meshes.new(MESH_NAME)
    data.from_pydata(parts.vertices, [], parts.faces)
    data.update()
    mannequin = bpy.data.objects.new(MESH_NAME, data)
    bpy.context.collection.objects.link(mannequin)
    for polygon in data.polygons:
        polygon.use_smooth = True
    for bone, indices in parts.weights.items():
        group = mannequin.vertex_groups.new(name=bone)
        group.add(indices, 1.0, "REPLACE")
    modifier = mannequin.modifiers.new("AI4Snow Armature Skin", "ARMATURE")
    modifier.object = rig
    mannequin.parent = rig
    mannequin.data.materials.append(_create_material(
        "Mannequin Matte Graphite", (0.105, 0.19, 0.255, 1.0), 0.28, 0.38
    ))
    mannequin["construction"] = "procedural anatomical lofts/capsules; one skinned mesh"
    mannequin["third_party_asset"] = False
    return mannequin


def _point_camera(camera: bpy.types.Object, target: tuple[float, float, float]) -> None:
    camera.rotation_euler = (Vector(target) - camera.location).to_track_quat("-Z", "Y").to_euler()


def _build_stage() -> bpy.types.Object:
    ground_material = _create_material("Ground", (0.055, 0.065, 0.085, 1.0), 0.0, 0.62)
    bpy.ops.mesh.primitive_plane_add(size=200.0, location=(0.0, 0.0, 0.0))
    ground = bpy.context.object
    ground.name = "Fixed Ground"
    ground.data.materials.append(ground_material)

    camera_data = bpy.data.cameras.new("Fixed 45deg Camera")
    camera = bpy.data.objects.new("Fixed 45deg Camera", camera_data)
    bpy.context.collection.objects.link(camera)
    camera.location = (3.7, -6.2, 2.75)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2.45
    camera.data.lens = 52.0
    _point_camera(camera, (0.0, 0.0, 1.02))
    bpy.context.scene.camera = camera

    lights = (
        ("Key", "AREA", (3.8, -4.0, 5.6), 900.0, 4.0, (1.0, 0.88, 0.76)),
        ("Fill", "AREA", (-4.0, -1.5, 3.4), 600.0, 3.0, (0.55, 0.72, 1.0)),
        ("Rim", "AREA", (0.0, 4.5, 4.2), 850.0, 3.0, (0.68, 0.82, 1.0)),
    )
    for name, kind, position, energy, size, color in lights:
        data = bpy.data.lights.new(name, kind)
        data.energy = energy
        data.shape = "DISK"
        data.size = size
        data.color = color
        light = bpy.data.objects.new(name, data)
        light.location = position
        _point_camera(light, (0.0, 0.0, 1.05))
        bpy.context.collection.objects.link(light)
    return camera


def build_avatar_scene() -> tuple[bpy.types.Object, bpy.types.Object, dict[str, str | None]]:
    _clear_scene()
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.color_mode = "RGBA"
    scene.world.color = (0.018, 0.024, 0.04)
    if scene.world.use_nodes:
        background = scene.world.node_tree.nodes.get("Background")
        background.inputs["Color"].default_value = (0.018, 0.028, 0.055, 1.0)
        background.inputs["Strength"].default_value = 0.32
    rig = _build_armature()
    mannequin = _build_mesh(rig)
    _build_stage()
    hierarchy = {bone.name: bone.parent.name if bone.parent else None for bone in rig.data.bones}
    return rig, mannequin, hierarchy

