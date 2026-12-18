"""Packaging API built on top of the existing Foundation result contract."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..api import FoundationResult, analyze_video
from .renderer import probe_video, render_human_annotation


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class HumanAnnotationResult:
    """The four public artifacts and machine-readable payload for one video."""

    video_path: Path
    output_dir: Path
    foundation_output_dir: Path
    annotated_path: Path
    pose_sequence_path: Path
    result_path: Path
    report_path: Path
    payload: dict[str, Any]


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _require_empty_target(path: Path, label: str) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f'{label}已存在且非空: {path}')


def _write_report(path: Path, payload: dict[str, Any]) -> None:
    video = payload['video']
    tracking = payload['tracking']
    pose = payload['pose_quality']
    runtime = payload['runtime_s']
    lines = [
        '# Human Annotation Report',
        '',
        f"- Status: **{payload['status']}**",
        f"- Video: `{video['path']}`",
        f"- Frames: {video['frame_count']}",
        f"- FPS: {video['fps']:.6f}",
        f"- Duration: {video['duration_s']:.6f} s",
        f"- Resolution: {video['width']}x{video['height']}",
        '',
        '## Foundation result',
        '',
        f"- Pose frames: {payload['foundation']['pose_frame_count']}",
        f"- Tracked frames: {tracking['tracked_frames']}",
        f"- Tracking success rate: {tracking['success_rate']:.6f}",
        f"- GOOD / UNCERTAIN / BAD: {pose['GOOD']} / {pose['UNCERTAIN']} / {pose['BAD']}",
        f"- PoseSequence SHA-256: `{payload['foundation']['pose_sequence_sha256']}`",
        '',
        '## Runtime',
        '',
        f"- Foundation: {runtime['foundation']:.6f} s",
        f"- Annotation rendering: {runtime['annotation_rendering']:.6f} s",
        f"- Packaging: {runtime['packaging']:.6f} s",
        f"- Total: {runtime['total']:.6f} s",
        '',
        '## Outputs',
        '',
        '- `annotated.mp4`',
        '- `pose_sequence.pt`',
        '- `result.json`',
        '- `HUMAN_ANNOTATION_REPORT.md`',
        '',
        'The annotation renderer consumed the saved Foundation result only; it did not run detection, tracking, or pose inference.',
    ]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def annotate_video(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    foundation_output_dir: str | Path,
) -> HumanAnnotationResult:
    """Run Foundation once, then package its result as four annotation artifacts."""

    resolved_video = _resolve_project_path(video_path)
    resolved_output = _resolve_project_path(output_dir)
    resolved_foundation_output = _resolve_project_path(foundation_output_dir)
    _require_empty_target(resolved_output, '人体标注输出')
    _require_empty_target(resolved_foundation_output, 'Foundation cache')
    started_at = time.perf_counter()

    foundation_result: FoundationResult = analyze_video(
        video_path=resolved_video,
        output_dir=resolved_foundation_output,
    )
    resolved_output.mkdir(parents=True, exist_ok=True)

    annotated_path = resolved_output / 'annotated.mp4'
    render = render_human_annotation(foundation_result, annotated_path)
    render_finished_at = time.perf_counter()

    pose_sequence_path = resolved_output / 'pose_sequence.pt'
    shutil.copy2(foundation_result.pose_sequence_path, pose_sequence_path)
    source_pose_hash = _sha256(foundation_result.pose_sequence_path)
    packaged_pose_hash = _sha256(pose_sequence_path)
    if source_pose_hash != packaged_pose_hash:
        raise RuntimeError('pose_sequence.pt 复制后 SHA-256 不一致')

    source_metadata = probe_video(resolved_video)
    quality_counts = Counter(
        str(value).upper() for value in foundation_result.pose_sequence.pose_quality
    )
    known_quality_total = sum(
        quality_counts.get(name, 0) for name in ('GOOD', 'UNCERTAIN', 'BAD')
    )
    pose_frame_count = foundation_result.pose_frames
    tracked_frames = foundation_result.tracked_frames
    packaged_at = time.perf_counter()
    result_path = resolved_output / 'result.json'
    report_path = resolved_output / 'HUMAN_ANNOTATION_REPORT.md'
    payload: dict[str, Any] = {
        'schema_version': 1,
        'feature': 'human_annotation',
        'status': 'PASS',
        'video_path': str(resolved_video),
        'frame_count': source_metadata.frame_count,
        'fps': source_metadata.fps,
        'duration_s': source_metadata.duration_s,
        'tracked_frames': tracked_frames,
        'tracking_success_rate': tracked_frames / pose_frame_count if pose_frame_count else None,
        'pose_frame_counts': {
            'GOOD': quality_counts.get('GOOD', 0),
            'UNCERTAIN': quality_counts.get('UNCERTAIN', 0),
            'BAD': quality_counts.get('BAD', 0),
        },
        'runtime': float(packaged_at - started_at),
        'video': {
            'path': str(resolved_video),
            'frame_count': source_metadata.frame_count,
            'fps': source_metadata.fps,
            'duration_s': source_metadata.duration_s,
            'width': source_metadata.width,
            'height': source_metadata.height,
        },
        'foundation': {
            'strategy': 'sparse_v1',
            'status': foundation_result.status,
            'analysis_fps': foundation_result.analysis_fps,
            'pose_frame_count': pose_frame_count,
            'runtime_s': foundation_result.runtime,
            'cache_dir': str(resolved_foundation_output),
            'pose_sequence_sha256': packaged_pose_hash,
        },
        'tracking': {
            'tracked_frames': tracked_frames,
            'pose_frame_count': pose_frame_count,
            'success_rate': tracked_frames / pose_frame_count if pose_frame_count else None,
        },
        'pose_quality': {
            'GOOD': quality_counts.get('GOOD', 0),
            'UNCERTAIN': quality_counts.get('UNCERTAIN', 0),
            'BAD': quality_counts.get('BAD', 0),
            'other': pose_frame_count - known_quality_total,
        },
        'annotation': {
            'path': str(annotated_path),
            'frame_count': render.frame_count,
            'fps': render.fps,
            'duration_s': render.duration_s,
            'width': render.width,
            'height': render.height,
        },
        'runtime_s': {
            'foundation': foundation_result.runtime,
            'annotation_rendering': render.runtime_s,
            'packaging': packaged_at - render_finished_at,
            'total': packaged_at - started_at,
        },
        'outputs': {
            'annotated_video': str(annotated_path),
            'pose_sequence': str(pose_sequence_path),
            'result_json': str(result_path),
            'report': str(report_path),
        },
    }
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    _write_report(report_path, payload)
    required = [annotated_path, pose_sequence_path, result_path, report_path]
    missing = [path for path in required if not path.is_file() or path.stat().st_size <= 0]
    if missing:
        raise RuntimeError('缺少人体标注输出: ' + ', '.join(str(path) for path in missing))

    return HumanAnnotationResult(
        video_path=resolved_video,
        output_dir=resolved_output,
        foundation_output_dir=resolved_foundation_output,
        annotated_path=annotated_path,
        pose_sequence_path=pose_sequence_path,
        result_path=result_path,
        report_path=report_path,
        payload=payload,
    )
