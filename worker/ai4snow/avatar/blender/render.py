"""Fixed-quality headless render configuration shared by A and B."""

from __future__ import annotations

from pathlib import Path
import time

import bpy


def configure_render(resolution: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.ffmpeg.ffmpeg_preset = "REALTIME"
    scene.render.ffmpeg.audio_codec = "NONE"
    scene.render.film_transparent = False


def render_animation(output_path: str | Path, resolution: int) -> float:
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_render(resolution)
    scene = bpy.context.scene
    scene.render.filepath = str(output)
    started = time.perf_counter()
    bpy.ops.render.render(animation=True)
    elapsed = time.perf_counter() - started
    if not output.is_file() or output.stat().st_size < 1024:
        raise RuntimeError(f"Blender did not create a valid MP4 at {output}")
    return elapsed


def render_qa_frames(output_directory: str | Path) -> list[Path]:
    directory = Path(output_directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    original_format = scene.render.image_settings.file_format
    original_path = scene.render.filepath
    scene.render.image_settings.file_format = "PNG"
    frames = sorted({scene.frame_start, (scene.frame_start + scene.frame_end) // 2, scene.frame_end})
    outputs = []
    for index, frame in enumerate(frames):
        scene.frame_set(frame)
        path = directory / f"qa_{index + 1:02d}_frame_{frame:04d}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        outputs.append(path)
    scene.render.image_settings.file_format = original_format
    scene.render.filepath = original_path
    return outputs

