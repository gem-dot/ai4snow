"""Single source of configuration for the local AI4Snow agent service."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env.agent", override=False)
    except ImportError:
        # The service can still use environment variables when python-dotenv is
        # intentionally not installed (for example in a minimal test runner).
        pass


_load_dotenv()


def _positive_int(name: str, default: int, *, lower: int = 1, upper: int = 100_000) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} 必须是整数") from exc
    if not lower <= value <= upper:
        raise ValueError(f"{name} 必须在 {lower} 到 {upper} 之间")
    return value


def _rooted_path(value: str, default: Path) -> Path:
    path = Path(value) if value else default
    return (ROOT / path).resolve() if not path.is_absolute() else path.expanduser().resolve()


@dataclass(frozen=True)
class Config:
    """Validated settings; paths are resolved relative to ``ai4snow/``, never CWD."""

    root: Path = ROOT
    api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    base_url: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    model: str = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
    input_dir: Path = _rooted_path(os.getenv("AI4SNOW_INPUT_DIR", ""), ROOT / "input")
    db_path: Path = _rooted_path(os.getenv("AI4SNOW_AGENT_DB", ""), ROOT / ".agent_runtime" / "agent.sqlite")
    trace_path: Path = _rooted_path(os.getenv("AI4SNOW_AGENT_TRACE", ""), ROOT / ".agent_runtime" / "trace.jsonl")
    cv_python: str = os.getenv("AI4SNOW_CV_PYTHON", "") or sys.executable
    pipeline_id: str = os.getenv("AI4SNOW_PIPELINE_ID", "jsba")
    max_steps: int = _positive_int("AGENT_MAX_STEPS", 6, upper=30)
    max_tool_calls: int = _positive_int("AGENT_MAX_TOOL_CALLS", 8, upper=50)
    max_tokens: int = _positive_int("AGENT_MAX_TOKENS", 14_000, upper=200_000)
    llm_timeout_seconds: int = _positive_int("DEEPSEEK_TIMEOUT_SECONDS", 45, upper=600)
    cv_timeout_seconds: int = _positive_int("AI4SNOW_CV_TIMEOUT_SECONDS", 3600, upper=86_400)
    cv_concurrency: int = _positive_int("AI4SNOW_CV_CONCURRENCY", 1, upper=2)
    cv_max_frames: int = _positive_int("AI4SNOW_CV_MAX_FRAMES", 0, lower=0, upper=1000000)
    cv_min_free_mb: int = _positive_int("AI4SNOW_CV_MIN_FREE_MB", 1024, lower=0, upper=1000000)
    server_port: int = _positive_int("AI4SNOW_AGENT_PORT", 8766, lower=1024, upper=65535)
    rag_mode: str = os.getenv("AI4SNOW_RAG_MODE", "off")
    rag_search: str = os.getenv("AI4SNOW_RAG_SEARCH", "bm25")


CONFIG = Config()
