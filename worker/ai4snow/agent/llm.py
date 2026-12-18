"""DeepSeek Responses API adapter plus a deterministic offline mock.

The Responses API is used because it supports returning ``function_call`` and
passing ``function_call_output`` back in a stateless tool loop.  No provider
client objects leak into LangGraph nodes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

from .config import Config


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class LLMResult:
    text: str
    tool_calls: list[ToolCall]
    total_tokens: int = 0


class LLM(Protocol):
    def complete(self, inputs: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResult: ...


class DeepSeekLLM:
    def __init__(self, config: Config):
        if not config.api_key:
            raise ValueError("缺少 DEEPSEEK_API_KEY")
        from openai import OpenAI
        self.config = config
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url,
                             timeout=config.llm_timeout_seconds, max_retries=0)

    @staticmethod
    def _content_text(item: Any) -> str:
        content = getattr(item, "content", None) or (item.get("content") if isinstance(item, dict) else None) or []
        if isinstance(content, str):
            return content
        return "".join(
            str(getattr(part, "text", None) or (part.get("text", "") if isinstance(part, dict) else ""))
            for part in content
        )

    def complete(self, inputs: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResult:
        request: dict[str, Any] = {"model": self.config.model, "input": inputs, "reasoning": {"effort": "none"}}
        if tools:
            request.update({"tools": tools, "tool_choice": "auto"})
        try:
            response = self.client.responses.create(**request)
        except Exception as exc:
            from openai import APIConnectionError, APITimeoutError, AuthenticationError, RateLimitError, APIStatusError
            if isinstance(exc, APITimeoutError):
                message = "DeepSeek 请求超时"
            elif isinstance(exc, AuthenticationError):
                message = "DeepSeek 密钥无效或认证失败"
            elif isinstance(exc, RateLimitError):
                message = "DeepSeek 限流，请稍后重试"
            elif isinstance(exc, APIStatusError) and exc.status_code == 402:
                message = "DeepSeek 余额不足"
            elif isinstance(exc, APIConnectionError):
                message = "无法连接 DeepSeek 服务"
            else:
                message = "DeepSeek API 请求失败"
            raise RuntimeError(message) from None
        if getattr(response, "status", "completed") not in (None, "completed"):
            raise RuntimeError("DeepSeek 返回未完成或失败的响应")
        output = getattr(response, "output", []) or []
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for item in output:
            item_type = getattr(item, "type", None) or (item.get("type") if isinstance(item, dict) else None)
            if item_type == "message":
                text_parts.append(self._content_text(item))
            elif item_type == "function_call":
                get = lambda field, default="": getattr(item, field, None) or (item.get(field, default) if isinstance(item, dict) else default)
                calls.append(ToolCall(str(get("call_id") or get("id")), str(get("name")), str(get("arguments", "{}"))))
        usage = getattr(response, "usage", None)
        total = int(getattr(usage, "total_tokens", 0) or 0)
        if not text_parts and not calls:
            raise RuntimeError("DeepSeek 返回空响应")
        if any(not call.call_id or not call.name for call in calls):
            raise RuntimeError("DeepSeek 返回无效工具调用")
        return LLMResult("\n".join(part for part in text_parts if part), calls, total)


class MockLLM:
    """Scripted model used only by unit/integration tests; never selected in production."""
    def __init__(self, results: list[LLMResult]):
        self.results = list(results)
        self.inputs: list[list[dict[str, Any]]] = []

    def complete(self, inputs: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResult:
        self.inputs.append(inputs)
        if not self.results:
            return LLMResult("证据不足，无法给出量化结论。", [])
        return self.results.pop(0)


def function_output(call: ToolCall, result: dict[str, Any]) -> dict[str, Any]:
    """Provider-neutral representation accepted by DeepSeek Responses input."""
    return {"type": "function_call_output", "call_id": call.call_id,
            "output": json.dumps(result, ensure_ascii=False, default=str)}
