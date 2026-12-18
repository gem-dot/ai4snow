"""Produce browser-compatible H.264 copies in the agent runtime cache."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from threading import Lock

_lock = Lock()


def browser_preview(source: Path, cache_root: Path, task_id: str) -> Path:
    import imageio_ffmpeg
    cache_root.mkdir(parents=True, exist_ok=True)
    target = cache_root / (task_id + '.mp4')
    with _lock:
        if target.is_file() and not target.is_symlink():
            return target
        fd, name = tempfile.mkstemp(prefix='preview-', suffix='.mp4', dir=cache_root)
        os.close(fd)
        tmp = Path(name)
        try:
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-i', str(source), '-c:v', 'libx264',
                            '-preset', 'fast', '-crf', '23', '-an', '-movflags', '+faststart', str(tmp)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
            try:
                os.link(tmp, target)  # no replacement of pre-existing files
            except FileExistsError:
                if not target.is_file() or target.is_symlink():
                    raise ValueError('预览缓存路径不可用')
            return target
        finally:
            tmp.unlink(missing_ok=True)
