"""Motion specialist. Summarize a completed task's COCO-17 cache, never run pose inference.

Only the isolated CV interpreter imports torch. No images, coordinate arrays or
local paths are returned to the model. Cutoffs are engineering filters, not norms.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from statistics import median

MIN_SCORE = 0.35
MIN_COVERAGE = 0.60
MIN_SAMPLES = 5
MAX_FILTER_SHIFT = 15
TREND_MARGIN = 8


def _angle(points, side):
    hip, knee, ankle = points[side::2]
    a, b = (math.dist(p[:2], knee[:2]) for p in (hip, ankle))
    if min(a, b) < 3:
        return None
    dot = sum((hip[i] - knee[i]) * (ankle[i] - knee[i]) for i in (0, 1))
    return math.degrees(math.acos(max(-1, min(1, dot / (a * b)))))


def frame_angles(raw, refined, found, crowd):
    """Require both hip/knee/ankle triplets in both cache versions."""
    if not found or crowd:
        return None
    for points in (raw, refined):
        if any(not all(map(math.isfinite, p)) or p[2] < MIN_SCORE for p in points):
            return None
    values = []
    for side in (0, 1):
        a, b = _angle(raw, side), _angle(refined, side)
        if a is None or b is None or abs(a - b) > MAX_FILTER_SHIFT:
            return None
        values.append(b)
    return values


def summarize(samples):
    """Consecutive temporal thirds, independent of apex labels and travel direction."""
    phases = []
    start = 0
    for i in range(3):
        n = len(samples) // 3 + int(i < len(samples) % 3)
        usable = [p for p in samples[start : start + n] if p is not None]
        phases.append({"valid": len(usable), "frames": n})
        if len(usable) >= max(MIN_SAMPLES, MIN_COVERAGE * n):
            phases[-1]["median_deg"] = [round(median(side), 1) for side in zip(*usable)]
        start += n
    if not all("median_deg" in p for p in phases):
        return {"status": "insufficient", "coverage": [[p["valid"], p["frames"]] for p in phases]}
    return {"status": "usable", "phases": phases, "pattern": pattern_for([p["median_deg"] for p in phases])}


def pattern_for(angles):
    first, mid, last = angles
    # Only name a direction if both legs support it against BOTH outer thirds.
    diffs = [mid[leg] - edge[leg] for leg in (0, 1) for edge in (first, last)]
    pattern = "mixed"
    if max(diffs) <= -TREND_MARGIN:
        pattern = "smaller_middle"
    elif min(diffs) >= TREND_MARGIN:
        pattern = "larger_middle"
    return pattern


def _read(path, spans):
    import torch

    torch.set_num_threads(1)
    data = torch.load(path, map_location="cpu", weights_only=True)
    n = len(data["keypoints"])
    for name in ("raw_keypoints", "keypoints", "found_mask", "crowd_mask"):
        t = data[name]
        mask = name.endswith("_mask")
        expected = (n,) if mask else (n, 17, 3)
        if t.shape != expected or t.dtype != (torch.bool if mask else torch.float32):
            raise ValueError("Unsupported RTMPose cache")
    if n > 180000 or any(not 0 <= start <= end < n for _, start, end in spans):
        raise ValueError("Incompatible video and time series")
    result = {}
    for turn, start, end in spans:
        sl = slice(start, end + 1)
        rows = [data[k][sl, 11:17].tolist() for k in ("raw_keypoints", "keypoints")]
        masks = [data[k][sl].tolist() for k in ("found_mask", "crowd_mask")]
        result[str(turn)] = summarize([frame_angles(*row) for row in zip(*rows, *masks)])
    return result


@lru_cache(maxsize=24)
def _run(python, path, signature, spans):
    # Cache only aggregated, immutable JSON. A replaced file or new window invalidates the key.
    output = subprocess.run(
        [python, "-I", "-B", str(Path(__file__).resolve()), str(path)],
        input=json.dumps(spans),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env={k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR", "LANG") if k in os.environ},
        check=True,
        timeout=15,
    )
    return output.stdout


def annotate(config, job, metrics, events):
    """Attach task-scoped evidence only after successful, authorized tool lookup."""
    tid = metrics.get("job_id")
    if not (
        config
        and job
        and job.get("state") == "completed"
        and job.get("id") == tid
        and isinstance(tid, str)
        and re.fullmatch("[a-f0-9]{16}", tid)
        and events
    ):
        return "unavailable"
    try:
        folder = config.root.resolve() / "output" / "runs" / tid
        path = folder / (tid + "_rtmpose_keypoints.pt")
        csv_path = folder / "review" / "pressure_curve_timeseries.csv"
        if (
            Path(job["run_dir"]).resolve() != folder
            or path.resolve() != path
            or csv_path.resolve() != csv_path
            or not path.is_file()
        ):
            return "unavailable"
        stat = path.stat()
        if not 0 < stat.st_size <= 96 * 1024 * 1024:
            return "invalid_cache"
        spans = tuple((e["turn_id"], e["start_frame"], e["end_frame"]) for e in events if e.get("continuous"))
        if not spans:
            return "no_contiguous_turns"
        sig = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        summaries = json.loads(_run(config.cv_python, path, sig, spans))
        if path.stat().st_mtime_ns != stat.st_mtime_ns:
            return "cache_changed"
        for e in events:
            row = summaries.get(str(e["turn_id"]))
            if row and e.get("continuous"):
                e["pose"] = {
                    **row,
                    "source": path.name,
                    "task_id": tid,
                    "turn_id": e["turn_id"],
                    "frames": [e["start_frame"], e["end_frame"]],
                }
        return "ok"
    except subprocess.TimeoutExpired:
        return "timeout"
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError):
        return "read_error"


def verified_pose(task_id, event):
    """Reject mismatched provenance, count errors or an unsupported pattern."""
    p = event.get("pose")
    if not isinstance(p, dict) or not event.get("continuous"):
        return None
    if (
        p.get("task_id") != task_id
        or p.get("turn_id") != event["turn_id"]
        or p.get("source") != f"{task_id}_rtmpose_keypoints.pt"
        or p.get("frames") != [event["start_frame"], event["end_frame"]]
    ):
        return None
    n = event["end_frame"] - event["start_frame"] + 1
    try:
        if p["status"] == "insufficient":
            counts = p["coverage"]
        elif p["status"] == "usable":
            counts = [[phase["valid"], phase["frames"]] for phase in p["phases"]]
        else:
            return None
        if len(counts) != 3 or any(
            type(a) != int or type(b) != int or not 0 <= a <= b or b != n // 3 + int(i < n % 3)
            for i, (a, b) in enumerate(counts)
        ):
            return None
        if any(a < max(MIN_SAMPLES, MIN_COVERAGE * b) for a, b in counts):
            return p if p["status"] == "insufficient" else None
        if p["status"] != "usable":
            return None
        angles = [phase["median_deg"] for phase in p["phases"]]
        if any(
            len(pair) != 2 or any(type(v) not in (int, float) or not 0 <= v <= 180 for v in pair)
            for pair in angles
        ):
            return None
        if p["pattern"] != pattern_for(angles):
            return None
        return p
    except (KeyError, TypeError, ValueError):
        return None


if __name__ == "__main__":
    print(json.dumps(_read(sys.argv[1], json.load(sys.stdin)), allow_nan=False))
