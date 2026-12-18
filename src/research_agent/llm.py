"""OpenAI-compatible chat models plus a deterministic mock for offline runs."""

from __future__ import annotations

import json
import os
import re
import uuid
from contextvars import ContextVar
from typing import Any, Iterator, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI
from pydantic import Field, PrivateAttr

from research_agent.config import Settings, get_settings

CURRENT_TASK: ContextVar[dict[str, Any] | None] = ContextVar("current_eval_task", default=None)


def _new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:12]}"


class ScriptedChatModel(BaseChatModel):
    """Returns a fixed sequence of AI messages. Used by unit tests."""

    responses: list[AIMessage] = Field(default_factory=list)
    _index: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:
        return self

    def _next(self) -> AIMessage:
        if not self.responses:
            return AIMessage(content="No scripted response configured.")
        message = self.responses[min(self._index, len(self.responses) - 1)]
        self._index += 1
        return message.model_copy(deep=True)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next())])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        message = self._next()
        text = message.content if isinstance(message.content, str) else ""
        if message.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(content="", tool_calls=message.tool_calls)
            )
            return
        if not text:
            yield ChatGenerationChunk(message=AIMessageChunk(content=""))
            return
        step = max(1, len(text) // 4)
        for i in range(0, len(text), step):
            yield ChatGenerationChunk(message=AIMessageChunk(content=text[i : i + step]))


class MockChatModel(BaseChatModel):
    """Heuristic / task-aware stand-in used when LLM_PROVIDER=mock."""

    @property
    def _llm_type(self) -> str:
        return "mock"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> MockChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._decide(messages))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        message = self._decide(messages)
        text = message.content if isinstance(message.content, str) else ""
        if message.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(content="", tool_calls=message.tool_calls)
            )
            return
        step = max(1, max(len(text), 1) // 3)
        for i in range(0, max(len(text), 1), step):
            piece = text[i : i + step] if text else ""
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))

    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        last = messages[-1] if messages else HumanMessage(content="")
        task = CURRENT_TASK.get()
        last_text = last.content if isinstance(getattr(last, "content", None), str) else ""
        retrying = isinstance(last, HumanMessage) and "tool_retry" in last_text

        if isinstance(last, ToolMessage):
            return AIMessage(content=_summarize_tools(tool_messages, task))

        question = _last_human_text(messages)
        if task and task.get("mock_plan") and (not tool_messages or retrying):
            calls = []
            for step in task["mock_plan"]:
                calls.append(
                    {
                        "name": step["tool"],
                        "args": step.get("args") or {},
                        "id": _new_call_id(),
                        "type": "tool_call",
                    }
                )
            return AIMessage(content="", tool_calls=calls)

        if tool_messages and not retrying:
            return AIMessage(content=_summarize_tools(tool_messages, task))

        planned = _heuristic_tool_call(question)
        if planned and not tool_messages:
            name, args = planned
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": name,
                        "args": args,
                        "id": _new_call_id(),
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content=f"Mock answer for: {question}")


def _last_human_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            content = message.content
            return content if isinstance(content, str) else str(content)
    return ""


def _summarize_tools(tool_messages: list[ToolMessage], task: dict[str, Any] | None) -> str:
    parts = []
    for message in tool_messages:
        name = getattr(message, "name", None) or "tool"
        parts.append(f"{name}: {message.content}")
    body = "\n".join(parts)
    prefix = ""
    if task and task.get("id"):
        prefix = f"Task {task['id']}. "
    return f"{prefix}Tool results:\n{body}"


def _heuristic_tool_call(question: str) -> tuple[str, dict[str, Any]] | None:
    q = question.lower()
    if any(word in q for word in ("python", "factorial", "fibonacci", "compute", "calculate")):
        code = "result = 1\nprint(result)"
        if "factorial" in q:
            match = re.search(r"factorial of (\d+)", q)
            n = match.group(1) if match else "10"
            code = f"import math\nresult = math.factorial({n})\nprint(result)"
        return "python_exec", {"code": code}
    if any(word in q for word in ("chinook", "track", "album", "invoice", "sql", "customer")):
        return "sql_query", {"query": "SELECT COUNT(*) AS n FROM Track"}
    if any(word in q for word in ("corpus", "notes", "documentation", "according to", "faiss")):
        return "doc_search", {"query": question}
    if any(word in q for word in ("search", "web", "latest", "news", "current")):
        return "web_search", {"query": question, "max_results": 3}
    return None


def build_chat_model(settings: Settings | None = None) -> BaseChatModel:
    settings = settings or get_settings()
    provider = (settings.llm_provider or os.getenv("LLM_PROVIDER") or "openai").lower()

    if provider == "mock":
        return MockChatModel()

    if provider == "gemini":
        api_key = settings.gemini_api_key or settings.openai_api_key
        return ChatOpenAI(
            model=settings.gemini_model,
            api_key=api_key or "missing",
            base_url=settings.gemini_base_url,
            temperature=0,
            streaming=True,
        )

    if provider == "ollama":
        return ChatOpenAI(
            model=settings.ollama_model,
            api_key=settings.openai_api_key or "ollama",
            base_url=settings.ollama_base_url,
            temperature=0,
            streaming=True,
        )

    kwargs: dict[str, Any] = {
        "model": settings.openai_model or "gpt-4o-mini",
        "api_key": settings.openai_api_key or os.getenv("OPENAI_API_KEY") or "missing",
        "temperature": 0,
        "streaming": True,
    }
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return ChatOpenAI(**kwargs)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except Exception:
        return max(1, len(text) // 4)


# Keep json imported for potential structured mock payloads.
_ = json
