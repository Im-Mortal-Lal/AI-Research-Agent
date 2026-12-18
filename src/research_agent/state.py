"""LangGraph state for the research agent."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    step_count: int
    retry_count: int
    last_error: str | None
    halted: bool
    tool_trace: list[dict[str, Any]]
