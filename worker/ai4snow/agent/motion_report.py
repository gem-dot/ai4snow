"""Extract reviewable events from the pipeline CSV; never infer sensor forces."""

from __future__ import annotations

import csv
import math
from pathlib import Path


def extract_events(path: Path, *, limit: int = 20, window_start: int = 0) -> list[dict]:
    groups: dict[int, list[tuple[int, float, float, bool]]] = {}
    origin = None
    seconds_per_frame = None
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"frame", "time_sec", "turn_id", "is_apex", "deviation"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("时间序列缺少必要字段")
        for row in reader:
            try:
                frame = int(row["frame"])
                sec = float(row["time_sec"])
                turn = int(row["turn_id"])
                deviation = float(row["deviation"])
                apex = int(row["is_apex"]) == 1
                # CV exports global frame numbers but time relative to the selected window.
                if frame >= 0 and math.isfinite(sec) and sec >= 0:
                    if origin is None:
                        origin = (frame, sec)
                    elif seconds_per_frame is None and frame > origin[0] and sec > origin[1]:
                        seconds_per_frame = (sec - origin[1]) / (frame - origin[0])
                if (
                    frame < 0
                    or turn <= 0
                    or not math.isfinite(sec)
                    or sec < 0
                    or not math.isfinite(deviation)
                ):
                    continue
                groups.setdefault(turn, []).append((frame, sec, deviation, apex))
            except (ValueError, TypeError, KeyError):
                continue
    offset = 0
    if type(window_start) is int and window_start > 0 and origin == (window_start, 0.0):
        if not seconds_per_frame:
            raise ValueError("不能还原视频时间")
        offset = window_start * seconds_per_frame
    events = []
    for turn, rows in sorted(groups.items())[:limit]:
        rows.sort(key=lambda r: r[0])
        if offset:
            rows = [(frame, sec + offset, deviation, apex) for frame, sec, deviation, apex in rows]
        continuous = bool(
            seconds_per_frame
            and all(
                row[0] == rows[0][0] + i
                and abs(row[1] - row[0] * seconds_per_frame) < seconds_per_frame * 0.05
                for i, row in enumerate(rows)
            )
        )
        marked = [r for r in rows if r[3]]
        peak = max(rows, key=lambda r: abs(r[2]))
        events.append(
            {
                "turn_id": turn,
                "continuous": continuous,
                "start_frame": rows[0][0],
                "end_frame": rows[-1][0],
                "start_sec": rows[0][1],
                "end_sec": rows[-1][1],
                "apex_sec": marked[0][1] if len(marked) == 1 else None,
                "max_abs_deviation_sec": peak[1],
                "max_abs_deviation": abs(peak[2]),
                "source": "review/pressure_curve_timeseries.csv",
                "limitation": "算法分段与 apex 是待视频核查的候选事件；偏差是归一化视觉代理，不是实测压力或动作错误。",
            }
        )
    return events


def review_events(metrics: dict) -> list[dict]:
    """Keep raw events for diagnostics but only cite timestamps inside the analysis window."""
    lo, hi = metrics.get("analysis_window_start"), metrics.get("analysis_window_end")
    if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi:
        return []
    return [
        event
        for event in metrics.get("motion_events", [])
        if lo <= event["start_frame"] <= event["end_frame"] <= hi
        and event["start_sec"] <= event["max_abs_deviation_sec"] <= event["end_sec"]
        and (event["apex_sec"] is None or event["start_sec"] <= event["apex_sec"] <= event["end_sec"])
    ]


def render_events(events: list[dict]) -> str:
    if not events:
        return "\nKey Motion Events：未找到可核查的有效分段；不能判断转弯阶段。"
    lines = ["\nKey Motion Events（Level 1：CSV 记录；Level 2：绝对偏差最大值计算）："]
    for e in events:
        apex = f"{e['apex_sec']:.2f}s" if e["apex_sec"] is not None else "未唯一标记"
        lines.append(
            f"- 候选转弯 {e['turn_id']}：{e['start_sec']:.2f}–{e['end_sec']:.2f}s；apex {apex}；代理曲线最大绝对偏差 {e['max_abs_deviation']:.3f}，位置 {e['max_abs_deviation_sec']:.2f}s。"
        )
    lines.append(
        "Interpretation（Level 3）：偏差较大的时间点可作为回看片段的候选，并不证明动作有误或实际受力异常。"
    )
    lines.append(
        "Evidence and Limitations（Level 4）：分段方向、三维关节角、左右转弯优劣和个性化纠错缺少充分验证，不能下结论。"
    )
    lines.append(
        "Coaching Suggestions：在上述时间点前后回看叠加视频，确认目标人物连续可见，再由教练或更多标注数据核查；不要仅凭代理曲线调整动作。"
    )
    return "\n".join(lines)
