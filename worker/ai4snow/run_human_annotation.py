#!/usr/bin/env python3
"""Command-line entry point for Foundation-backed 2D human annotation."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from foundation.human_annotation import HumanAnnotationResult, annotate_video


PROJECT_ROOT = Path(__file__).resolve().parent
SUPPORTED_EXTENSIONS = {'.mp4', '.mov', '.m4v'}
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / 'output' / 'human_annotation'
FOUNDATION_CACHE_ROOT = PROJECT_ROOT / 'output' / 'foundation' / 'human_annotation'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Video -> Foundation detection/tracking/pose -> annotated.mp4.'
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--video', help='One .mp4, .mov, or .m4v video.')
    source.add_argument('--input-dir', help='Directory containing supported videos (non-recursive).')
    parser.add_argument(
        '--output',
        help='Output directory for one --video. Defaults to output/human_annotation/<video_stem>/.',
    )
    return parser


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def sanitize_name(value: str) -> str:
    name = re.sub(r'[^0-9A-Za-z._-]+', '_', value).strip('._-')
    return name or 'video'


def collect_videos(video_value: str | None, input_dir_value: str | None) -> list[Path]:
    if video_value:
        candidates = [resolve_project_path(video_value)]
    else:
        input_dir = resolve_project_path(str(input_dir_value))
        if not input_dir.is_dir():
            raise NotADirectoryError(f'输入目录不存在: {input_dir}')
        candidates = sorted(
            (
                path.resolve()
                for path in input_dir.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
            ),
            key=lambda path: path.name.lower(),
        )
        if not candidates:
            raise ValueError(f'输入目录中没有支持的视频: {input_dir}')
    for video in candidates:
        if video.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f'不支持的视频扩展名: {video}')
        if not video.is_file():
            raise FileNotFoundError(f'输入视频不存在: {video}')
    return candidates


def allocate_names(videos: list[Path]) -> list[str]:
    counts: dict[str, int] = {}
    names: list[str] = []
    for video in videos:
        base = sanitize_name(video.stem)
        counts[base] = counts.get(base, 0) + 1
        names.append(base if counts[base] == 1 else f'{base}_{counts[base]}')
    return names


def print_result(result: HumanAnnotationResult) -> None:
    payload = result.payload
    print('\n===== AI4Snow Human Annotation =====\n')
    print(f"Video: {payload['video']['path']}")
    print(f"Frames / FPS: {payload['video']['frame_count']} / {payload['video']['fps']:.6f}")
    print(
        f"Tracked: {payload['tracking']['tracked_frames']}/"
        f"{payload['tracking']['pose_frame_count']} "
        f"({payload['tracking']['success_rate']:.2%})"
    )
    print(f"Foundation runtime: {payload['runtime_s']['foundation']:.3f} s")
    print(f"Annotation runtime: {payload['runtime_s']['annotation_rendering']:.3f} s")
    print(f"Total runtime: {payload['runtime_s']['total']:.3f} s")
    print(f'Output: {result.output_dir}')
    print('\nSTATUS: PASS')


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.input_dir and args.output:
            raise ValueError('--output 只能与单个 --video 一起使用')
        videos = collect_videos(args.video, args.input_dir)
        names = allocate_names(videos)
        failures: list[tuple[Path, Exception]] = []
        for video, name in zip(videos, names):
            output_dir = resolve_project_path(args.output) if args.output else DEFAULT_OUTPUT_ROOT / name
            cache_name = sanitize_name(output_dir.name) if args.output else name
            foundation_dir = FOUNDATION_CACHE_ROOT / cache_name
            try:
                result = annotate_video(
                    video_path=video,
                    output_dir=output_dir.resolve(),
                    foundation_output_dir=foundation_dir.resolve(),
                )
                print_result(result)
            except Exception as exc:
                failures.append((video, exc))
                print(f'\n[Human Annotation Error] {video}: {exc}', file=sys.stderr)
        return 1 if failures else 0
    except Exception as exc:
        print(f'\n[Human Annotation Error] {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
