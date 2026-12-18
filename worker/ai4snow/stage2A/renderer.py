"""Fixed-camera mesh renderer for canonical H36M17 skeleton video."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import trimesh

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from canonicalizer import BONES


BACKGROUND = "#0b1220"
LEFT_COLOR = np.array([0.20, 0.63, 1.00, 1.0])
RIGHT_COLOR = np.array([1.00, 0.48, 0.22, 1.0])
CENTER_COLOR = np.array([0.88, 0.93, 1.00, 1.0])
JOINT_COLOR = np.array([0.96, 0.98, 1.00, 1.0])


def _unit_sphere() -> tuple[np.ndarray, np.ndarray]:
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)


SPHERE_VERTICES, SPHERE_FACES = _unit_sphere()


def sphere_triangles(center: np.ndarray, radius: float) -> np.ndarray:
    vertices = center[None] + radius * SPHERE_VERTICES
    return vertices[SPHERE_FACES]


def cylinder_triangles(start: np.ndarray, end: np.ndarray, radius: float, sections: int = 8) -> np.ndarray:
    axis = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    length = float(np.linalg.norm(axis))
    if length < 1e-8:
        return np.zeros((0, 3, 3), dtype=np.float64)
    direction = axis / length
    helper = np.array([0.0, 0.0, 1.0]) if abs(direction[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    basis_u = np.cross(direction, helper)
    basis_u /= np.linalg.norm(basis_u)
    basis_v = np.cross(direction, basis_u)
    angles = np.linspace(0.0, 2.0 * np.pi, sections, endpoint=False)
    radial = radius * (np.cos(angles)[:, None] * basis_u + np.sin(angles)[:, None] * basis_v)
    ring_start = start[None] + radial
    ring_end = end[None] + radial
    triangles: list[np.ndarray] = []
    for index in range(sections):
        nxt = (index + 1) % sections
        triangles.append(np.stack((ring_start[index], ring_start[nxt], ring_end[index])))
        triangles.append(np.stack((ring_start[nxt], ring_end[nxt], ring_end[index])))
        triangles.append(np.stack((start, ring_start[nxt], ring_start[index])))
        triangles.append(np.stack((end, ring_end[index], ring_end[nxt])))
    return np.stack(triangles)


def _group_color(group: str) -> np.ndarray:
    if group == "left":
        return LEFT_COLOR
    if group == "right":
        return RIGHT_COLOR
    return CENTER_COLOR


def skeleton_mesh(joints: np.ndarray, joint_radius: float, bone_radius: float) -> tuple[np.ndarray, np.ndarray]:
    triangles: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    for joint in joints:
        mesh = sphere_triangles(joint, joint_radius)
        triangles.append(mesh)
        colors.append(np.repeat(JOINT_COLOR[None], len(mesh), axis=0))
    for _, parent, child, group in BONES:
        mesh = cylinder_triangles(joints[parent], joints[child], bone_radius)
        if len(mesh):
            triangles.append(mesh)
            colors.append(np.repeat(_group_color(group)[None], len(mesh), axis=0))
    return np.concatenate(triangles), np.concatenate(colors)


def _limits(values: np.ndarray, minimum_span: float, margin: float) -> tuple[float, float]:
    low = float(np.min(values))
    high = float(np.max(values))
    center = 0.5 * (low + high)
    span = max(high - low, minimum_span)
    return center - span * (0.5 + margin), center + span * (0.5 + margin)


def render_skeleton_video(
    joints_3d: np.ndarray,
    timestamps: np.ndarray,
    output_path: Path,
    *,
    fps: float,
    size: int = 512,
) -> float:
    """Render real low-poly spheres/cylinders from a fixed canonical front view."""

    start_time = time.perf_counter()
    joints = np.asarray(joints_3d, dtype=np.float64)
    if joints.ndim != 3 or joints.shape[1:] != (17, 3):
        raise ValueError(f"joints_3d must be [T,17,3], got {joints.shape}")
    if len(joints) != len(timestamps):
        raise ValueError("joints/timestamps length mismatch")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Matplotlib's vertical axis is Z. Canonical axes are X=right, Y=up,
    # Z=forward, so display coordinates are (X, forward, up).
    display = joints[..., [0, 2, 1]]
    x_limits = _limits(display[..., 0], 2.4, 0.10)
    depth_limits = _limits(display[..., 1], 2.0, 0.10)
    up_limits = _limits(display[..., 2], 4.0, 0.08)
    ranges = (
        x_limits[1] - x_limits[0],
        depth_limits[1] - depth_limits[0],
        up_limits[1] - up_limits[0],
    )

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (size, size),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create render video: {output_path}")

    dpi = 100
    fig = plt.figure(figsize=(size / dpi, size / dpi), dpi=dpi, facecolor=BACKGROUND)
    ax = fig.add_subplot(111, projection="3d", facecolor=BACKGROUND)
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax.set_xlim(*x_limits)
    ax.set_ylim(*depth_limits)
    ax.set_zlim(*up_limits)
    ax.set_box_aspect(ranges)
    ax.set_proj_type("persp", focal_length=0.9)
    ax.view_init(elev=6.0, azim=-90.0)
    ax.set_axis_off()
    title = ax.text2D(
        0.03,
        0.96,
        "AI4Snow · MotionAGFormer-XS · Canonical 3D",
        transform=ax.transAxes,
        color="#dce8f8",
        fontsize=9,
        va="top",
    )
    timer = ax.text2D(
        0.03,
        0.91,
        "",
        transform=ax.transAxes,
        color="#91a4bc",
        fontsize=8,
        va="top",
    )
    collection: Poly3DCollection | None = None
    joint_radius = 0.055
    bone_radius = 0.027
    try:
        for frame_index, frame_joints in enumerate(display):
            if collection is not None:
                collection.remove()
            triangles, colors = skeleton_mesh(frame_joints, joint_radius, bone_radius)
            collection = Poly3DCollection(
                triangles,
                facecolors=colors,
                edgecolors="none",
                linewidths=0.0,
                antialiased=False,
            )
            ax.add_collection3d(collection)
            timer.set_text(f"t = {float(timestamps[frame_index]):6.2f} s   frame {frame_index + 1}/{len(display)}")
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
            writer.write(bgr)
            if (frame_index + 1) % 50 == 0 or frame_index + 1 == len(display):
                print(f"[Stage2A render] {frame_index + 1}/{len(display)}", flush=True)
    finally:
        writer.release()
        plt.close(fig)
    if not output_path.is_file() or output_path.stat().st_size <= 0:
        raise RuntimeError(f"Renderer produced no video: {output_path}")
    return time.perf_counter() - start_time

