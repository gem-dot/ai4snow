#!/usr/bin/env python3
"""Thin unified launcher for the frozen Round2 Avatar Preview v1 renderer.

This entrypoint intentionally contains no Foundation, pose, Stage3A, or
Solver logic. It delegates motion-to-preview rendering to the existing
``ski_motion/render_avatar_preview.py`` adapter and therefore preserves the
Stage4 mannequin, rig, material, camera, and Workbench policy.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RENDERER = ROOT / "ski_motion" / "render_avatar_preview.py"
DEFAULT_AVATAR_PYTHON = Path(sys.executable)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, required=True, help="optimized_avatar_motion.npz")
    parser.add_argument("--output", type=Path, required=True, help="preview MP4 path")
    parser.add_argument("--python", dest="avatar_python", type=Path, default=DEFAULT_AVATAR_PYTHON,
                        help="Python executable with bpy 4.5.12")
    parser.add_argument("--resolution", type=int, default=320)
    parser.add_argument("--fps", type=float, default=30.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.motion.is_file():
        raise FileNotFoundError(f"motion file not found: {args.motion}")
    if not RENDERER.is_file():
        raise FileNotFoundError(f"frozen preview renderer not found: {RENDERER}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(args.avatar_python), str(RENDERER),
        "--motion", str(args.motion.resolve()),
        "--output", str(args.output.resolve()),
        "--resolution", str(args.resolution),
        "--fps", str(args.fps),
    ]
    completed = subprocess.run(command, cwd=str(ROOT), check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
