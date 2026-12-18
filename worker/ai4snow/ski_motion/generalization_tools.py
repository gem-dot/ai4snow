#!/usr/bin/env python3
"""Utilities for the locked Stage5 generalization experiment.

This module is intentionally an evaluation/orchestration helper.  It does not
modify any Foundation, lifting, cleanup, solver, or Avatar implementation.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "worker/ai4snow/ski_motion/output/generalization"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_paths(paths: Iterable[Path]) -> dict[str, str]:
    return {str(p): sha256(p) for p in paths if p.is_file()}


def git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def video_info(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {
        "path": str(path.resolve()), "frames": frames, "fps": fps,
        "width": width, "height": height,
        "duration_sec": frames / fps if fps > 0 else None,
    }


def foundation_stats(path: Path, start: int | None = None, end: int | None = None) -> dict[str, Any]:
    import torch

    d = torch.load(path, map_location="cpu", weights_only=False)
    n = len(d["timestamp"])
    s, e = (0, n) if start is None else (start, end)
    q = list(d.get("pose_quality", []))[s:e]
    conf = d["keypoint_confidence"].detach().cpu().numpy()[s:e]
    boxes = d["boxes_xyxy"].detach().cpu().numpy()[s:e]
    wh = boxes[:, 2:] - boxes[:, :2]
    scale = np.linalg.norm(wh, axis=1)
    tracking = d["tracking_found"].detach().cpu().numpy()[s:e].astype(bool)
    return {
        "frames": int(e - s),
        "valid_frame_fraction": float(np.mean(tracking)) if len(tracking) else 0.0,
        "quality_ratio": {name: float(sum(x == name for x in q) / max(len(q), 1)) for name in ("GOOD", "UNCERTAIN", "BAD")},
        "confidence_mean": float(np.mean(conf)) if conf.size else 0.0,
        "confidence_median": float(np.median(conf)) if conf.size else 0.0,
        "confidence_p10": float(np.quantile(conf, 0.1)) if conf.size else 0.0,
        "bbox_scale_mean": float(np.mean(scale)) if scale.size else 0.0,
        "bbox_scale_std": float(np.std(scale)) if scale.size else 0.0,
        "bbox_scale_min": float(np.min(scale)) if scale.size else 0.0,
        "bbox_scale_max": float(np.max(scale)) if scale.size else 0.0,
        "pose_quality": {name: int(sum(x == name for x in q)) for name in ("GOOD", "UNCERTAIN", "BAD")},
    }


def sample_contact_sheet(video: Path, output: Path, samples_per_sec: float, label: str) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open rendered video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    count = max(1, int(round(n / fps * samples_per_sec)))
    indices = np.linspace(0, max(0, n - 1), count).astype(int)
    thumbs: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        cv2.putText(frame, f"{label} f={idx}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        thumbs.append(frame)
    cap.release()
    cols = 4
    rows = max(1, (len(thumbs) + cols - 1) // cols)
    sheet = np.zeros((rows * 180, cols * 320, 3), dtype=np.uint8)
    for i, thumb in enumerate(thumbs):
        sheet[(i // cols) * 180:(i // cols + 1) * 180, (i % cols) * 320:(i % cols + 1) * 320] = thumb
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet)
    return {"video": str(video), "output": str(output), "sample_count": len(thumbs), "fps_sampling": samples_per_sec}


def json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def environment() -> dict[str, Any]:
    import scipy
    import torch
    import numpy

    result = {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__,
        "device": "cpu", "bpy": None, "avatar_python": None,
    }
    try:
        import bpy  # type: ignore
        result["bpy"] = bpy.app.version_string
    except Exception:
        pass
    avatar_python = Path(sys.executable)
    if avatar_python.is_file():
        result["avatar_python"] = str(avatar_python)
        try:
            probe = subprocess.check_output(
                [str(avatar_python), "-c", "import bpy; print(bpy.app.version_string)"],
                text=True,
                stderr=subprocess.STDOUT,
            ).strip()
            result["bpy"] = probe
        except Exception as error:
            result["bpy_error"] = str(error)
    return result
