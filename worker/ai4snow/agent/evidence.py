"""Deterministic fact extraction and conservative rendering of CV evidence."""
from __future__ import annotations

import math
import re
from typing import Any

DEFINITIONS = {
    "sync_score": ("0–100 内部代理分数", "clip(100*(0.58*((correlation+1)/2)+0.42*(1-rmse)), 0, 100)"),
    "correlation": ("无量纲", "视觉代理曲线与参考曲线的相关系数"),
    "rmse": ("无量纲", "视觉代理曲线与参考曲线的均方根误差"),
    "mae": ("无量纲", "视觉代理曲线与参考曲线的平均绝对误差"),
    "turn_count": ("个", "分析窗口内检测到的转弯数"),
    "mean_apex_lag_frames": ("帧", "各转弯代理峰值帧减顶点帧的均值"),
    "mean_apex_lag_seconds": ("秒", "平均顶点偏移帧数除以帧率"),
    "mean_apex_pressure": ("无量纲代理值", "各转弯视觉代理曲线峰值均值"),
}
LIMITATIONS = "单目视觉代理，非足底压力传感器实测；未标定为滑雪能力评分。"


def numeric_claim_failures(answer: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    failures = []
    for fact in records:
        name = fact['metric_name']
        pattern = re.compile(r'(?<![\w])' + re.escape(name) + r'\s*[:=：]\s*([−+-]?\d+(?:\.\d+)?)', re.I)
        for match in pattern.finditer(answer):
            text = match.group(1).replace('−', '-')
            claimed = float(text)
            decimals = len(text.split('.')[1]) if '.' in text else 0
            tolerance = 0.5 * 10 ** -decimals + 1e-9
            if abs(claimed - fact['metric_value']) > tolerance:
                failures.append({'metric': name, 'claimed': claimed, 'expected': fact['metric_value'], 'task_id': fact['source_task_id']})
    return failures


def fact_records(data: dict[str, Any], task_id: str) -> list[dict[str, Any]]:
    window = {"start_frame": data.get("analysis_window_start"), "end_frame": data.get("analysis_window_end")}
    records = []
    score, corr, rmse = (data.get(k) for k in ("sync_score", "correlation", "rmse"))
    score_consistent = False
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (score, corr, rmse)):
        score_consistent = abs(score - max(0, min(100, 100 * (0.58 * ((corr + 1) / 2) + 0.42 * (1 - rmse))))) < 0.05
    for name, (unit, definition) in DEFINITIONS.items():
        value = data.get(name)
        if name == "sync_score" and not score_consistent:
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            records.append({"metric_name": name, "metric_value": value, "unit": unit,
                            "evidence_class": "derived_metric", "source_task_id": task_id, "source": "get_pressure_metrics:review/pressure_curve_metrics.json",
                            "analysis_window": window, "definition": definition, "limitations": LIMITATIONS})
    return records


def render_facts(records: list[dict[str, Any]]) -> str:
    if not records:
        return "证据不足：没有可验证的有限数值指标。"
    first = records[0]
    window = first["analysis_window"]
    window_text = f"{window['start_frame']}–{window['end_frame']} 帧" if all(isinstance(window[x], int) for x in ('start_frame', 'end_frame')) else '未知'
    lines = [f"任务 {first['source_task_id']} 的可核验指标（分析窗口：{window_text}；来源：pressure_curve_metrics.json）："]
    for fact in records:
        lines.append(f"- {fact['metric_name']}：{fact['metric_value']:.6g} {fact['unit']}。{fact['definition']}。")
    lines.append("\n解释：以上是从视频关键点计算的曲线指标，不能直接观测真实压力，也不能由单次数据判定具体动作问题。"
                 "\n证据限制：这些数据是视觉推导的压力代理，不是传感器实测或牛顿值；sync_score 不是标定的滑雪能力评分，也不是单纯的时间同步指标。单次窗口的结果不能单独证明技术水平或训练进步。"
                 "\n下一步：使用相近机位和完整的多转弯片段复核视频与分析窗口；在取得可比较证据前，不依据这些代理值断言技术进步或给出针对性动作纠正。")
    return "\n".join(lines)
