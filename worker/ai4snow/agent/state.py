"""State passed by LangGraph.  Large source files are always represented by references."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    middle_run_id: str
    handoff_id: str
    handoff_completed_id: str
    reference_video_id: str
    target_video_id: str
    comparison_context_requested: bool
    task_id: str
    session_id: str
    user_query: str
    requested_video: str
    task_type: str
    coach_intent: str
    profile_video_id: str
    seen_review_id: str
    prior_review: dict[str, Any]
    video_lessons: list[dict[str, Any]]
    video_review: bool
    coach_profile: dict[str, Any]
    analysis_status: str
    tool_results: list[dict[str, Any]]
    agent_outputs: dict[str, str]
    validation: dict[str, Any]
    error: str | None
    trace: list[dict[str, Any]]
    llm_input: list[dict[str, Any]]
    pending_calls: list[dict[str, Any]]
    step_count: int
    tool_count: int
    token_usage: int
    answer: str
    chat_history: list[dict[str, str]]
