"""Harness: hard tool constraints, bounded execution, evidence checks and JSONL tracing."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Callable

from .cv_jobs import CVJobs
from .evidence import DEFINITIONS, fact_records
from .motion_report import extract_events, review_events
from .pose_evidence import annotate
from .store import AgentStore


def _stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    schema: dict[str, Any]
    allowed_roles: frozenset[str]
    handler: Callable[..., Any]
    timeout_seconds: int = 10

    def as_deepseek_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.schema,
        }


class TraceRecorder:
    def __init__(self, path: Path):
        self.path, self.lock = path, RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        safe = {
            k: v for k, v in record.items() if "key" not in k.lower() and "authorization" not in k.lower()
        }
        with self.lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"at": _stamp(), **safe}, ensure_ascii=False, default=str) + "\n")


class ToolRegistry:
    def __init__(self, store: AgentStore, jobs: CVJobs):
        self.store, self.jobs = store, jobs
        self.tools: dict[str, ToolSpec] = {}
        self._register(
            "analyze_ski_video",
            "提交输入白名单目录内的视频进行本地 CV 分析。",
            {"video_path": {"type": "string", "maxLength": 512}},
            {"motion"},
            self._analyze,
            5,
        )
        self._register(
            "get_analysis_status",
            "查询真实视频任务状态。",
            {"task_id": {"type": "string", "maxLength": 128}},
            {"motion", "compare"},
            self._status,
        )
        self._register(
            "get_pressure_metrics",
            "读取已完成任务的实际视觉压力代理指标 JSON。",
            {"task_id": {"type": "string", "maxLength": 128}},
            {"motion", "compare"},
            self._metrics,
        )
        self._register(
            "get_turn_segments",
            "从真实逐帧 CSV 汇总转弯代理曲线片段。",
            {"task_id": {"type": "string", "maxLength": 128}},
            {"motion"},
            self._turn_segments,
        )
        self._register(
            "compare_sessions",
            "比较两个已完成任务共有的有限数值指标。",
            {
                "left_task_id": {"type": "string", "maxLength": 128},
                "right_task_id": {"type": "string", "maxLength": 128},
            },
            {"compare"},
            self._compare,
        )
        self._register(
            "list_recent_sessions",
            "列出最近本地分析任务，不包含原始文件内容。",
            {},
            {"motion", "compare"},
            self.store.recent_jobs,
        )

    def _register(
        self,
        name: str,
        description: str,
        properties: dict[str, Any],
        roles: set[str],
        handler: Callable[..., Any],
        timeout: int = 10,
    ) -> None:
        schema = {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }
        self.tools[name] = ToolSpec(name, description, schema, frozenset(roles), handler, timeout)

    def schemas(self, role: str) -> list[dict[str, Any]]:
        return [tool.as_deepseek_tool() for tool in self.tools.values() if role in tool.allowed_roles]

    @staticmethod
    def _validate(spec: ToolSpec, arguments: Any) -> str | None:
        if not isinstance(arguments, dict):
            return "参数必须为 JSON 对象"
        properties = spec.schema["properties"]
        if set(arguments) != set(properties):
            return "参数字段必须与工具 Schema 完全一致"
        for key, description in properties.items():
            value = arguments[key]
            if description.get("type") == "string" and (
                not isinstance(value, str) or len(value) > description.get("maxLength", 4096)
            ):
                return f"{key} 必须是长度合规的字符串"
        return None

    def invoke(
        self, role: str, name: str, arguments: Any, *, session_id: str | None = None
    ) -> dict[str, Any]:
        spec = self.tools.get(name)
        if spec is None or role not in spec.allowed_roles:
            return {"ok": False, "error_type": "authorization", "error": "工具不存在或当前 Agent 无权调用"}
        invalid = self._validate(spec, arguments)
        if invalid:
            return {"ok": False, "error_type": "validation", "error": invalid}
        try:
            if name == "list_recent_sessions":
                # A session is supplied by the service, never the model.
                return {"ok": True, "data": spec.handler(session_id=session_id)}
            return {"ok": True, "data": spec.handler(**arguments)}
        except (ValueError, KeyError, FileNotFoundError) as exc:
            return {"ok": False, "error_type": "data", "error": str(exc)}
        except Exception as exc:
            return {"ok": False, "error_type": "tool", "error": f"{type(exc).__name__}: {str(exc)[:200]}"}

    def _status(self, task_id: str) -> dict[str, Any]:
        job = self.store.get_job(task_id)
        if not job:
            raise KeyError("未知任务编号")
        return {key: job[key] for key in ("id", "state", "message", "created_at", "updated_at")}

    def _analyze(self, video_path: str) -> dict[str, Any]:
        job = self.jobs.submit(video_path)
        # Do not put a local absolute filename into the model context.
        return {key: job[key] for key in ("id", "state", "message", "created_at", "updated_at")}

    def _metrics(self, task_id: str) -> dict[str, Any]:
        data = self.store.metrics(task_id)
        job = self.store.get_job(task_id)
        path = Path(job["run_dir"]) / "review" / "pressure_curve_timeseries.csv"
        try:
            data["motion_events"] = (
                extract_events(path, window_start=data.get("analysis_window_start")) if path.is_file() else []
            )
        except (OSError, ValueError, csv.Error):
            data["motion_events"] = []
            data["motion_events_error"] = "逐帧数据不可用或格式错误"
        return data

    def _turn_segments(self, task_id: str) -> dict[str, Any]:
        job = self.store.get_job(task_id)
        if not job or job["state"] != "completed" or not job.get("run_dir"):
            raise ValueError("仅支持已经完成且有结果目录的任务")
        path = Path(job["run_dir"]) / "review" / "pressure_curve_timeseries.csv"
        if not path.is_file():
            raise FileNotFoundError("缺少逐帧 CSV")
        groups: dict[str, list[float]] = {}
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                label = row.get("turn_id", "")
                try:
                    if label and label != "0":
                        groups.setdefault(label, []).append(float(row["deviation"]))
                except (KeyError, TypeError, ValueError):
                    continue
        turns = [
            {
                "turn_id": key,
                "frames": len(values),
                "mean_deviation": round(sum(values) / len(values), 5),
                "max_abs_deviation": round(max(abs(value) for value in values), 5),
            }
            for key, values in sorted(groups.items())[:30]
            if values
        ]
        return {
            "task_id": task_id,
            "turns": turns,
            "measurement_note": "数值来自视觉压力代理曲线，不是压力传感器。",
        }

    def _compare(self, left_task_id: str, right_task_id: str) -> dict[str, Any]:
        left, right = self.store.metrics(left_task_id), self.store.metrics(right_task_id)
        left_window = (left.get("analysis_window_start"), left.get("analysis_window_end"))
        right_window = (right.get("analysis_window_start"), right.get("analysis_window_end"))
        equal_length = (
            all(isinstance(x, int) and not isinstance(x, bool) for x in (*left_window, *right_window))
            and left_window[1] - left_window[0] == right_window[1] - right_window[0]
        )
        deltas: dict[str, dict[str, float]] = {}
        for key in sorted(set(left) & set(right)):
            a, b = left[key], right[key]
            if (
                isinstance(a, (int, float))
                and not isinstance(a, bool)
                and isinstance(b, (int, float))
                and not isinstance(b, bool)
            ):
                deltas[key] = {"before": float(a), "after": float(b), "delta": round(float(b) - float(a), 5)}
        return {
            "left_task_id": left_task_id,
            "right_task_id": right_task_id,
            "deltas": deltas,
            "comparable": False,
            "equal_window_length": equal_length,
            "left_window": left_window,
            "right_window": right_window,
            "caution": "仅对同名数值作差；比较不控制机位、视频质量或 pipeline 版本。",
        }


class Harness:
    def __init__(
        self, registry: ToolRegistry, trace: TraceRecorder, *, max_steps: int, max_tools: int, max_tokens: int
    ):
        self.registry, self.trace = registry, trace
        self.max_steps, self.max_tools, self.max_tokens = max_steps, max_tools, max_tokens

    def allow_model_step(self, state: dict[str, Any]) -> str | None:
        if state.get("step_count", 0) >= self.max_steps:
            return "step_budget_exhausted"
        if state.get("token_usage", 0) >= self.max_tokens:
            return "token_budget_exhausted"
        return None

    def call(
        self, state: dict[str, Any], role: str, name: str, arguments: Any, *, call_id: str = ""
    ) -> dict[str, Any]:
        import time

        from .middle_trace import note, stamp

        started, clock = stamp(), time.monotonic()
        if state.get("tool_count", 0) >= self.max_tools:
            result = {"ok": False, "error_type": "budget", "error": "工具调用预算耗尽"}
        elif isinstance(arguments, dict) and any(
            not self.registry.store.can_access_task(state.get("session_id"), arguments[k])
            for k in ("task_id", "left_task_id", "right_task_id")
            if isinstance(arguments.get(k), str) and arguments[k]
        ):
            result = {"ok": False, "error_type": "authorization", "error": "任务不属于当前会话"}
        elif (
            name == "compare_sessions"
            and isinstance(arguments, dict)
            and not all(
                isinstance(arguments.get(key), str)
                and (arguments[key] == state.get("task_id") or arguments[key] in state.get("user_query", ""))
                for key in ("left_task_id", "right_task_id")
            )
        ):
            result = {
                "ok": False,
                "error_type": "validation",
                "error": "比较对象未由用户明确指定；请确认两个任务后再比较",
            }
        else:
            result = self.registry.invoke(role, name, arguments, session_id=state.get("session_id"))
            if (
                name == "get_pressure_metrics"
                and role == "motion"
                and result.get("ok")
                and state.get("video_review")
                and arguments.get("task_id") == state.get("task_id")
                and self.registry.store.can_access_task(
                    state.get("session_id"), state["task_id"], allow_legacy=False
                )
            ):
                data = result["data"]
                data["pose_status"] = annotate(
                    getattr(self.registry.jobs, "config", None),
                    self.registry.store.get_job(state["task_id"]),
                    data,
                    review_events(data),
                )
        self.trace.write(
            {
                "task_id": state.get("task_id"),
                "session_id": state.get("session_id"),
                "role": role,
                "event": "tool_call",
                "tool": name,
                "call_id": call_id,
                "arguments": {
                    k: v
                    for k, v in arguments.items()
                    if k in {"task_id", "left_task_id", "right_task_id"}
                    and isinstance(v, str)
                    and len(v) <= 128
                }
                if isinstance(arguments, dict)
                else None,
                "ok": result.get("ok"),
                "error_type": result.get("error_type"),
                "pose_status": (result.get("data") or {}).get("pose_status")
                if name == "get_pressure_metrics"
                else None,
            }
        )
        note(
            "tool",
            {
                "tool": name,
                "arguments": arguments,
                "call_id": call_id,
                "task_id": state.get("task_id"),
                "role": role,
                "started_at": started,
                "finished_at": stamp(),
                "duration_s": time.monotonic() - clock,
                "result": result,
                "status": "completed" if result.get("ok") else "failed",
                "retry_triggered": False,
            },
        )
        return result

    def validate_comparison_context(self, state: dict[str, Any]) -> dict[str, Any]:
        session = state.get("session_id", "")
        reference = state.get("reference_video_id") or ""
        target = state.get("target_video_id") or ""
        context = self.registry.store.video_context(session)
        error = None
        tasks = []
        if not reference or not target:
            error = "请先明确选择参考视频和目标视频。"
        elif reference == target:
            error = "参考视频和目标视频必须是不同的视频。"
        elif context.get("reference_artifact_id") != reference or context.get("target_artifact_id") != target:
            error = "视频角色已变更，请重新确认。"
        else:
            for artifact in (reference, target):
                tid = self.registry.store.artifact_task(session, artifact)
                job = self.registry.store.get_job(tid) if tid else None
                if not job:
                    error = "视频不属于当前会话或资产不存在。"
                    break
                if job["state"] != "completed" or job["cancel_requested"]:
                    error = "视频任务未完成、失败或已取消，暂不能比较。"
                    break
                folder = Path(job.get("run_dir") or "").resolve()
                output = (self.registry.jobs.config.root / "output").resolve()
                if not folder.is_relative_to(output) or not any(
                    p.is_file() and p.resolve().is_relative_to(folder) for p in folder.glob("*_overlay.mp4")
                ):
                    error = "分析视频文件缺失或位置无效。"
                    break
                try:
                    if not fact_records(self.registry.store.metrics(tid), tid):
                        raise ValueError("没有有效指标")
                except (ValueError, KeyError, OSError):
                    error = "视频分析结果缺失或无效，暂不能比较。"
                    break
                tasks.append(tid)
        if not error:
            current = self.registry.store.video_context(session)
            if (
                current.get("reference_artifact_id") != reference
                or current.get("target_artifact_id") != target
            ):
                error = "视频角色在检查期间已变更，请重新确认。"
        result = {
            "ok": error is None,
            "error": error,
            "reference_video_id": reference,
            "target_video_id": target,
            "tasks": tasks,
        }
        self.trace.write(
            {
                "event": "comparison_context_validation",
                "session_id": session,
                "ok": result["ok"],
                "reference_video_id": reference,
                "target_video_id": target,
                "tasks": tasks,
                "reason": error,
            }
        )
        return result

    @staticmethod
    def current_metrics(state: dict[str, Any]) -> dict[str, Any]:
        """One successful tool snapshot for this turn and task, even after retries."""
        task = state.get("task_id")
        for entry in reversed(state.get("tool_results", [])):
            result = entry.get("result", {})
            if entry.get("tool") == "get_pressure_metrics" and result.get("ok"):
                data = result.get("data")
                if task and isinstance(data, dict) and data.get("job_id") == task:
                    return data
        return {}

    def validate_evidence(self, state: dict[str, Any]) -> dict[str, Any]:
        evidence = [entry for entry in state.get("tool_results", []) if entry.get("result", {}).get("ok")]
        data = self.current_metrics(state)
        records = fact_records(data, data["job_id"]) if data else []
        comparison = next(
            (entry["result"].get("data") for entry in evidence if entry.get("tool") == "compare_sessions"),
            None,
        )
        role = state.get("task_type")
        absent_metrics = (
            sorted(set(DEFINITIONS) - {record["metric_name"] for record in records})
            if role == "motion"
            else []
        )
        insufficient = (role == "motion" and not records) or (role == "compare" and not comparison)
        passed = bool(state.get("answer", "").strip()) and not insufficient
        reason = "ok" if passed else "缺少可验证指标证据或回答为空"
        return {
            "passed": passed,
            "reason": reason,
            "evidence_tools": [entry["tool"] for entry in evidence],
            "facts": records,
            "evidence_classes": {
                "A": "tool observation only",
                "B": "derived verified fact records",
                "C": "hypothesis requires evidence and uncertainty",
                "D": "general source-linked coaching knowledge",
            },
            "comparison_compatible": comparison.get("comparable") if comparison else None,
            "equal_window_length": comparison.get("equal_window_length") if comparison else None,
            "missing_or_invalid_metrics": absent_metrics,
        }
