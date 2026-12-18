"""LangGraph orchestration: deterministic route, bounded tool loop, specialist, coach, validator."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import teaching_rag, video_coach
from .agents import (
    COACHING_PROMPT,
    ROLE_PROMPTS,
    coach_intent,
    measurement_limit,
    role_for_intent,
)
from .coaching import relevant_skill, update_profile
from .config import Config
from .cv_jobs import CVJobs
from .evidence import numeric_claim_failures, render_facts
from .harness import Harness
from .llm import LLM, ToolCall, function_output
from .middle_trace import MiddleTrace, ObservedLLM, note
from .motion_report import render_events, review_events
from .state import AgentState


def _event(state: AgentState, event: str, **extra: Any) -> list[dict[str, Any]]:
    return [*state.get("trace", []), {"event": event, **extra}]


def updated_history(state: AgentState, answer: str) -> list[dict[str, str]]:
    return [
        *state.get("chat_history", []),
        {"role": "user", "content": state["user_query"]},
        {"role": "assistant", "content": answer},
    ][-8:]


def recent_context(state: AgentState) -> str:
    """Retain the newest complete turns instead of cutting a JSON string mid-message."""
    turns = state.get("chat_history", [])[-6:]
    while turns:
        text = json.dumps(turns, ensure_ascii=False)
        if len(text) <= 4000:
            return text
        turns = turns[2:]
    return "[]"


def is_metric_lookup(query: str) -> bool:
    return bool(
        re.fullmatch(
            r"(?:请|帮我)?(?:查看|读取并解释|解释|查询)?(?:刚才|刚刚|这次|这个|当前|这段)?(?:视频)?的?\s*"
            r"(?:sync_score|同步指标|候选转弯时间点)(?:是多少|在哪|有哪些|呢)?[？?。！!]*",
            query.strip(),
            re.I,
        )
    )


def build_graph(config: Config, llm: LLM, jobs: CVJobs, harness: Harness, checkpointer=None):
    """Build an executable StateGraph; all tool effects remain behind ``Harness``."""
    middle = (
        MiddleTrace(config, harness, type(llm).__module__ + "." + type(llm).__qualname__)
        if os.getenv("MIDDLE_TEST_ENABLED", "").lower() in {"1", "true"}
        else None
    )
    # MiddleTrace stores complete inputs. Keep raw retrieved passages out of it.
    rag_llm = llm
    rag_enabled = config.rag_mode in {"local", "http"}
    if middle:
        llm = ObservedLLM(llm)

    def route(state: AgentState) -> dict[str, Any]:
        query, task = state["user_query"], state.get("task_id")
        handoff = state.get("handoff_id")
        prior = state.get("prior_review", {})
        if handoff or prior.get("task_id") != task or state.get("requested_video"):
            prior = {}
        reply = bool(prior and re.fullmatch(r"(?:单板|双板)(?:初学者|新手|中级|高级)?[。！! ]*", query))
        profile = update_profile(state.get("coach_profile"), "我是" + query if reply else query)
        intent = coach_intent(query, task, profile)
        follow = bool(prior and video_coach.is_followup(query))
        personal_pose = video_coach.personal_pose_question(query, bool(prior))
        if prior and personal_pose and video_coach.turn_number(query) is None:
            follow = True
        if (
            (task or personal_pose)
            and intent != "session_comparison"
            and (
                video_coach.turn_number(query) is not None
                or personal_pose
                or follow
                or re.search("我的动作|我的问题|我有哪些问题|还有哪里|我该改|哪里值得关注|这次滑行", query)
            )
        ):
            intent = "video_analysis"
        elif (
            intent != "session_comparison"
            and rag_enabled
            and teaching_rag.teaching_question(query)
            and not state.get("requested_video")
        ):
            intent = "general_coaching"
        role = "motion" if handoff else role_for_intent(intent, query, task)
        review = (
            role == "motion"
            and not is_metric_lookup(query)
            and not measurement_limit(query)
            and (
                handoff
                or follow
                or personal_pose
                or video_coach.teaching_request(query)
                or (
                    re.search(
                        "分析|复盘|帮我看|评价|点评|怎么样|我的动作|我的问题|我有哪些问题|我该改", query
                    )
                    and not re.search("指标|公式|进度|状态|压力值|rmse", query, re.I)
                )
            )
        )
        return {
            "task_type": role,
            "profile_video_id": task or "",
            "prior_review": prior
            if follow or is_metric_lookup(query) or measurement_limit(query) or intent == "greeting"
            else {},
            "analysis_status": "",
            "video_lessons": [],
            "video_review": bool(review),
            "coach_intent": intent,
            "coach_profile": profile,
            "step_count": 0,
            "tool_count": 0,
            "token_usage": 0,
            "tool_results": [],
            "agent_outputs": {},
            "pending_calls": [],
            "error": None,
            "llm_input": [],
            "answer": "",
            "trace": [{"event": "route", "role": role, "intent": intent}],
        }

    def after_route(state: AgentState) -> str:
        if state.get("handoff_id"):
            return "handoff_evidence"
        if state.get("comparison_context_requested"):
            return "comparison_context"
        if state.get("requested_video"):
            return "submit_video"
        query = state["user_query"].lower()
        if measurement_limit(query):
            return "validate"
        if (
            state["video_review"]
            and not state.get("task_id")
            and not re.search(r"\.(mp4|mov|m4v|avi)\b", query)
        ):
            return "validate"
        if state["task_type"] == "coach":
            return "coach"
        # Exact follow-ups already identify the tool. Never infer an alternative video.
        if (
            state["task_type"] == "motion"
            and state.get("task_id")
            and (is_metric_lookup(query) or state["video_review"])
            and harness.registry.store.can_access_task(
                state.get("session_id"), state["task_id"], allow_legacy=False
            )
        ):
            return "handoff_evidence"
        return "specialist"

    def comparison_context(state: AgentState) -> dict[str, Any]:
        result = harness.validate_comparison_context(state)
        answer = (
            "已确认当前会话选择的参考视频和目标视频，且两者分析结果可读取。参考视频仅供参考；目前尚未实现动作对齐或可信的定量技术比较。"
            if result["ok"]
            else result["error"]
        )
        return {
            "answer": answer,
            "chat_history": updated_history(state, answer),
            "validation": {"passed": result["ok"], "reason": result["error"] or "角色和资产已验证"},
            "trace": _event(state, "comparison_context", ok=result["ok"]),
        }

    def handoff_evidence(state: AgentState) -> dict[str, Any]:
        task_id = state["task_id"]
        call_id = "handoff_" + state["handoff_id"] if state.get("handoff_id") else "review_" + uuid4().hex
        result = harness.call(state, "motion", "get_pressure_metrics", {"task_id": task_id}, call_id=call_id)
        status = "completed" if result.get("ok") else "failed"
        if result.get("error_type") == "data":
            job = harness.registry.store.get_job(task_id)
            if job and job["state"] != "completed":
                status = job["state"]
        return {
            "tool_results": [{"tool": "get_pressure_metrics", "result": result}],
            "tool_count": 1,
            "analysis_status": status,
            "answer": "已读取视频指标。" if result.get("ok") else "",
            "trace": _event(
                state,
                "handoff_evidence" if state.get("handoff_id") else "tool_result",
                tool="get_pressure_metrics",
                ok=result.get("ok"),
            ),
        }

    def submit_video(state: AgentState) -> dict[str, Any]:
        try:
            job = jobs.submit(state["requested_video"])
            return {
                "task_id": job["id"],
                "analysis_status": job["state"],
                "trace": _event(state, "video_submitted", task_id=job["id"]),
            }
        except Exception as exc:
            return {
                "error": f"视频提交失败: {type(exc).__name__}: {str(exc)[:200]}",
                "trace": _event(state, "video_submission_failed", error=type(exc).__name__),
            }

    def after_submission(state: AgentState) -> str:
        return (
            "validate" if state.get("error") else ("specialist" if state["task_type"] != "coach" else "coach")
        )

    def specialist(state: AgentState) -> dict[str, Any]:
        role = state["task_type"]
        denied = harness.allow_model_step(state)
        if denied:
            return {
                "agent_outputs": {**state.get("agent_outputs", {}), role: "已达到执行预算，停止继续查询。"},
                "pending_calls": [],
                "trace": _event(state, denied, role=role),
            }
        inputs = list(state.get("llm_input", []))
        if not inputs:
            inputs = [
                {"role": "system", "content": ROLE_PROMPTS[role]},
                {
                    "role": "user",
                    "content": f"近期对话：{recent_context(state)}\n用户问题：{state['user_query']}\n当前任务编号：{state.get('task_id') or '未知'}",
                },
            ]
        try:
            started = time.monotonic()
            response = llm.complete(inputs, harness.registry.schemas(role))
            calls = [
                {"call_id": call.call_id, "name": call.name, "arguments": call.arguments}
                for call in response.tool_calls
            ]
            return {
                "answer": response.text or "已读取证据。",
                "llm_input": inputs,
                "pending_calls": calls,
                "agent_outputs": {**state.get("agent_outputs", {}), role: response.text},
                "step_count": state.get("step_count", 0) + 1,
                "token_usage": state.get("token_usage", 0) + response.total_tokens,
                "trace": _event(
                    state,
                    "specialist_model_response",
                    role=role,
                    tools=[call["name"] for call in calls],
                    duration_s=round(time.monotonic() - started, 3),
                    tokens=response.total_tokens,
                ),
            }
        except Exception as exc:
            return {
                "error": f"{role} 模型调用失败: {type(exc).__name__}: {str(exc)[:200]}",
                "pending_calls": [],
                "trace": _event(state, "model_error", role=role, error=type(exc).__name__),
            }

    def after_specialist(state: AgentState) -> str:
        if state.get("error"):
            return "validate"
        return "tools" if state.get("pending_calls") else "coach"

    def tools(state: AgentState) -> dict[str, Any]:
        role = state["task_type"]
        inputs = list(state.get("llm_input", []))
        results = list(state.get("tool_results", []))
        trace = list(state.get("trace", []))
        count = state.get("tool_count", 0)
        analysis_status = state.get("analysis_status", "")
        for item in state.get("pending_calls", []):
            call = ToolCall(item["call_id"], item["name"], item["arguments"])
            try:
                arguments = json.loads(call.arguments)
            except (TypeError, json.JSONDecodeError):
                arguments = None
            result = harness.call(
                {**state, "tool_count": count}, role, call.name, arguments, call_id=call.call_id
            )
            count += 1
            inputs.append(
                {
                    "type": "function_call",
                    "call_id": call.call_id,
                    "name": call.name,
                    "arguments": call.arguments,
                }
            )
            inputs.append(function_output(call, result))
            results.append({"tool": call.name, "result": result})
            if result.get("ok") and isinstance(result.get("data"), dict):
                data = result["data"]
                if call.name == "get_analysis_status" and data.get("id") == state.get("task_id"):
                    analysis_status = data.get("state", analysis_status)
                elif call.name == "get_pressure_metrics" and data.get("job_id") == state.get("task_id"):
                    analysis_status = "completed"
            trace.append({"event": "tool_result", "tool": call.name, "ok": result.get("ok")})
        return {
            "llm_input": inputs,
            "tool_results": results,
            "tool_count": count,
            "pending_calls": [],
            "trace": trace,
            "analysis_status": analysis_status,
        }

    def coach_prompt(state: AgentState, packet=None, lessons=()) -> str:
        if state.get("coach_intent") == "greeting" and state.get("task_type") == "coach":
            return f"用户说「{state['user_query']}」。只用一句话自然回应。"
        profile = state.get("coach_profile", {})
        skill = relevant_skill(state["user_query"], profile) if state.get("task_type") == "coach" else None
        history = "[]" if packet else recent_context(state)
        prompt = (
            f"教学上下文：{json.dumps({'profile': profile, 'skill': skill}, ensure_ascii=False)}\n"
            f"近期对话：{history}\n用户问题：{state['user_query']}"
        )
        if state.get("task_type") == "coach":
            return prompt

        validated = harness.validate_evidence(state)
        summaries = [
            {
                "tool": entry["tool"],
                "ok": entry["result"].get("ok"),
                "error_type": entry["result"].get("error_type"),
            }
            for entry in state.get("tool_results", [])[-8:]
        ]
        evidence = json.dumps(
            {
                "facts": validated["facts"],
                "tool_results": summaries,
                "comparison_compatible": validated.get("comparison_compatible"),
            },
            ensure_ascii=False,
        )
        specialist_note = state.get("agent_outputs", {}).get(state["task_type"], "")
        prompt += f"\n专业 Agent 摘要：{specialist_note}\n已验证工具证据（唯一量化事实来源）：{evidence}"
        if packet:
            prompt += video_coach.prompt_for(packet, lessons)
        note(
            "coach_transport",
            {
                "facts": validated["facts"],
                "review": packet,
                "evidence_json": evidence,
                "specialist_note": specialist_note,
                "skill": skill,
                "profile": profile,
                "prompt": prompt,
            },
        )
        return prompt

    def coach(state: AgentState) -> dict[str, Any]:
        if state.get("error"):
            return {
                "answer": "任务暂时无法完成：" + str(state["error"]),
                "trace": _event(state, "coach_skipped_error"),
            }
        denied = harness.allow_model_step(state)
        if denied:
            return {
                "answer": "已达到 Agent 执行预算，无法安全形成更多结论。",
                "trace": _event(state, denied, role="coach"),
            }
        result = None
        query = state["user_query"]
        if rag_enabled and state["task_type"] == "coach" and not state.get("requested_video"):
            result = teaching_rag.lookup(
                config, query, state.get("coach_profile", {}), state.get("coach_intent")
            )
        hits = result.get("hits", []) if result else []
        if rag_enabled and state["task_type"] == "coach" and teaching_rag.requested(query):
            missing = set(teaching_rag.requested(query)) - {h["system"] for h in hits}
            if missing:
                return {
                    "answer": "当前缺少可核验的 "
                    + "、".join(sorted(missing))
                    + " 资料，无法确认该问题。"
                    + (
                        "JSBA 技术手册为中文节选，部分书页尚未收录。考级要求另查公开标准。"
                        if "JSBA" in missing
                        else ""
                    ),
                    "trace": _event(state, "rag_no_evidence", mode=(result or {}).get("mode")),
                }
        packet, lessons, mode = None, [], "off"
        if state.get("video_review"):
            metrics = harness.current_metrics(state)
            if not metrics or not harness.validate_evidence(state)["facts"]:
                return {"answer": "证据不足", "trace": _event(state, "coach_no_evidence")}
            packet = video_coach.review_packet(state, metrics)
            if packet["requested_turn"] is not None and not packet["choices"]:
                return {"answer": "{}", "trace": _event(state, "review_turn_unavailable")}
            if packet["learner_report"] == "stop":
                return {"answer": "{}", "trace": _event(state, "review_prerequisite_missing")}
            lessons, mode = video_coach.retrieve_lessons(config, packet)
        if hits:
            prompt = (
                f"用户问题：{query}\n教学背景：{json.dumps(state.get('coach_profile', {}), ensure_ascii=False)}"
                + teaching_rag.context(hits)
            )
        else:
            prompt = coach_prompt(state, packet, lessons)
        try:
            response = (rag_llm if hits else llm).complete(
                [{"role": "system", "content": COACHING_PROMPT}, {"role": "user", "content": prompt}]
            )
            answer, refs = teaching_rag.grounded(response.text, hits) if hits else (response.text, [])
            details = (
                {"retrieval": result.get("mode"), "sources": refs, "retrieved_ids": [h["id"] for h in hits]}
                if result
                else {}
            )
            if packet and mode != "off":
                details = {
                    "retrieval": mode,
                    "retrieved_ids": list(dict.fromkeys(l["id"] for l in lessons)),
                    "sources": [],
                }
            return {
                "video_lessons": lessons,
                "answer": answer or "证据不足，暂不提供结论。",
                "step_count": state.get("step_count", 0) + 1,
                "token_usage": state.get("token_usage", 0) + response.total_tokens,
                "trace": _event(state, "coach_model_response", tokens=response.total_tokens, **details),
            }
        except Exception as exc:
            if packet:
                return {
                    "answer": "教练服务暂不可用",
                    "trace": _event(state, "coach_model_error", error=type(exc).__name__),
                }
            return {
                "error": f"coaching 模型调用失败: {type(exc).__name__}: {str(exc)[:200]}",
                "trace": _event(state, "coach_model_error", error=type(exc).__name__),
            }

    def validate(state: AgentState) -> dict[str, Any]:
        validation = harness.validate_evidence(state)
        trace = list(state["trace"])
        limit = measurement_limit(state["user_query"])
        answer = state.get("answer", "")
        if state.get("error"):
            answer = f"任务未完成：{state['error']}。原始视频与既有 CV 文件未被修改。"
        elif any(term in state["user_query"] for term in ("悬崖", "雪崩区", "高风险跳台")):
            answer = "这类动作和地形风险较高，不适合仅凭远程文字安排训练。请在安全开放的初学区域练习，并由持证教练现场评估与指导。"
        elif limit:
            answer = limit
            if not state.get("handoff_id"):
                validation.update(passed=True, reason="确定性说明当前测量能力边界，不声明视频事实")
        elif any(term in state["user_query"] for term in ("左右转", "左转还是右转", "左转和右转")):
            answer = "目前候选转弯没有经验证的左右方向标签，也没有可比的技术表现真值，因此不能判断左转还是右转更好。可以回看分段视频，并请教练或使用带方向标注的样本核查。"
        elif state["video_review"] and not state.get("task_id") and not state.get("tool_results"):
            answer = (
                "当前对话还没有关联视频。请附上想复盘的滑行片段，或告诉我想练的技术，我可以先讲通用练习。"
            )
        elif not validation["passed"]:
            if state.get("analysis_status") in {"queued", "running"}:
                answer = "视频任务正在排队或分析中，尚未生成可验证指标；完成后可直接继续提问。"
            else:
                answer = (
                    "证据不足，暂不输出量化动作结论。请等待任务完成或检查任务状态；比较需要两次已完成的分析。"
                )
        elif state.get("task_type") == "motion":
            validation["numeric_claim_failures"] = numeric_claim_failures(answer, validation["facts"])
            answer = render_facts(validation["facts"])
            events = review_events(harness.current_metrics(state))
            answer = "Observed Facts（Level 1/2）\n" + answer + render_events(events)
            if state.get("video_review"):
                packet = video_coach.review_packet(state, harness.current_metrics(state))
                plan = video_coach.check_plan(state["answer"], packet, state["video_lessons"])
                summary = video_coach.render_review(packet, plan, state["coach_profile"])
                answer += video_coach.pose_details(packet)
                if any(step["event"] == "coach_model_error" for step in state["trace"]):
                    summary = "教练服务暂不可用，以下为本地复盘。\n\n" + summary
                answer = (
                    summary
                    if packet["requested_turn"] is not None and not packet["choices"]
                    else summary + "\n\n" + answer
                )
                validation["review"] = {
                    "task_id": packet["task_id"],
                    "turn_id": plan["turn_id"],
                    "contrast_id": packet["contrast_id"],
                    "pose": packet["pose"],
                    "learner_report": packet["learner_report"],
                    "systems": packet["systems"],
                    "discipline": packet["discipline"],
                    "focus": plan["focus"],
                    "rejected": plan["rejected"],
                    "sources": [{"id": r["id"], "label": r["label"]} for r in plan["refs"]],
                    "event_source": "review/pressure_curve_timeseries.csv" if plan["turn_id"] else None,
                }
                if trace and trace[-1]["event"] == "coach_model_response" and "retrieval" in trace[-1]:
                    trace[-1] = {**trace[-1], "sources": validation["review"]["sources"]}
            if any(term in state["user_query"].lower() for term in ("速度", "speed", "时速")):
                answer = "当前工具结果没有经过验证的速度指标，无法给出滑行速度。\n\n" + answer
            if validation.get("missing_or_invalid_metrics"):
                answer += (
                    "\n未提供或无法验证的指标：" + "、".join(validation["missing_or_invalid_metrics"]) + "。"
                )
            validation["model_text_replaced"] = (
                "review" not in validation or "question" in validation["review"]["rejected"]
            )
            validation["reason"] = (
                "按字段核对回看问题、事件和教材来源，数值由本任务证据生成"
                if "review" in validation
                else "使用结构化事实确定性生成"
            )
        elif state.get("task_type") == "compare":
            answer = (
                "两次结果的分析窗口长度不同或缺少完整窗口信息，不能据此认定训练进步或退步。"
                if not validation.get("equal_window_length")
                else "两次分析窗口长度一致，但工具未确认机位、采集条件或算法版本，尚不能据此认定训练进步或退步。"
            )
            validation["model_text_replaced"] = True
        harness.trace.write(
            {
                "task_id": state.get("task_id"),
                "session_id": state.get("session_id"),
                "role": state.get("task_type"),
                "event": "validation",
                "passed": validation["passed"],
                "reason": validation["reason"],
                "tool_count": state.get("tool_count", 0),
                "token_usage": state.get("token_usage", 0),
                "path": trace,
                "review": validation.get("review"),
                "fact_refs": [
                    {"metric": f["metric_name"], "task": f["source_task_id"], "source": f["source"]}
                    for f in validation.get("facts", [])
                ],
                "numeric_claim_failures": validation.get("numeric_claim_failures", []),
                "missing_or_invalid_metrics": validation.get("missing_or_invalid_metrics", []),
                "model_text_replaced": validation.get("model_text_replaced", False),
            }
        )
        return {
            "answer": answer,
            "validation": validation,
            "chat_history": updated_history(state, answer),
            "handoff_completed_id": state.get("handoff_id", ""),
            "prior_review": validation.get("review", state.get("prior_review", {})),
            "trace": [*trace, {"event": "validated", "passed": validation["passed"]}],
        }

    graph = StateGraph(AgentState)
    for name, function in (
        ("route", route),
        ("handoff_evidence", handoff_evidence),
        ("comparison_context", comparison_context),
        ("submit_video", submit_video),
        ("specialist", specialist),
        ("tools", tools),
        ("coach", coach),
        ("validate", validate),
    ):
        graph.add_node(name, middle.wrap(name, function) if middle else function)
    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        after_route,
        {
            "submit_video": "submit_video",
            "specialist": "specialist",
            "coach": "coach",
            "validate": "validate",
            "handoff_evidence": "handoff_evidence",
            "comparison_context": "comparison_context",
        },
    )
    graph.add_conditional_edges(
        "submit_video",
        after_submission,
        {"specialist": "specialist", "coach": "coach", "validate": "validate"},
    )
    graph.add_conditional_edges(
        "specialist", after_specialist, {"tools": "tools", "coach": "coach", "validate": "validate"}
    )

    def after_tools(state: AgentState) -> str:
        if state.get("analysis_status") in {"queued", "running"} and any(
            e.get("tool") == "get_analysis_status"
            and e.get("result", {}).get("ok")
            and e.get("result", {}).get("data", {}).get("id") == state.get("task_id")
            for e in state.get("tool_results", [])
        ):
            return "validate"
        return "specialist"

    graph.add_conditional_edges("tools", after_tools, {"specialist": "specialist", "validate": "validate"})
    graph.add_conditional_edges(
        "handoff_evidence",
        lambda state: (
            "coach"
            if state.get("video_review") and state.get("analysis_status") == "completed"
            else "validate"
        ),
        {"coach": "coach", "validate": "validate"},
    )
    graph.add_edge("coach", "validate")
    graph.add_edge("comparison_context", END)
    graph.add_edge("validate", END)
    return graph.compile(checkpointer=checkpointer or MemorySaver())
