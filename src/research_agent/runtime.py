"""Shared helpers for invoking the compiled graph."""

from __future__ import annotations

import uuid
from typing import Any, Iterator

from langchain_core.messages import AIMessage, HumanMessage

from research_agent.graph import reject_pending_tools, snapshot_status, thread_config
from research_agent.observability import RunLogger


def new_thread_id() -> str:
    return uuid.uuid4().hex


def initial_state(message: str) -> dict[str, Any]:
    return {
        "messages": [HumanMessage(content=message)],
        "step_count": 0,
        "retry_count": 0,
        "last_error": None,
        "halted": False,
        "tool_trace": [],
    }


def invoke_turn(graph, message: str, thread_id: str, logger: RunLogger | None = None) -> dict[str, Any]:
    logger = logger or RunLogger()
    config = thread_config(thread_id)
    logger.write("run_start", thread_id=thread_id, message=message)
    graph.invoke(initial_state(message), config)
    status = snapshot_status(graph, thread_id)
    logger.write("run_pause_or_end", **status)
    return status


def resume_turn(
    graph,
    thread_id: str,
    approved: bool,
    note: str = "",
    logger: RunLogger | None = None,
) -> dict[str, Any]:
    logger = logger or RunLogger()
    config = thread_config(thread_id)
    status = snapshot_status(graph, thread_id)
    if not status["interrupted"]:
        raise RuntimeError("thread is not waiting for approval")
    logger.write("resume", thread_id=thread_id, approved=approved, note=note)
    if approved:
        graph.invoke(None, config)
    else:
        reject_pending_tools(graph, thread_id, note=note)
        graph.invoke(None, config)
    status = snapshot_status(graph, thread_id)
    logger.write("resume_done", **status)
    return status


def collect_tool_names(graph, thread_id: str) -> list[str]:
    snap = graph.get_state(thread_config(thread_id))
    names: list[str] = []
    for message in snap.values.get("messages") or []:
        calls = getattr(message, "tool_calls", None) or []
        for call in calls:
            name = call.get("name")
            if name:
                names.append(name)
    return names


def serialize_messages(graph, thread_id: str) -> list[dict[str, Any]]:
    snap = graph.get_state(thread_config(thread_id))
    serialized = []
    for message in snap.values.get("messages") or []:
        item = {
            "type": message.__class__.__name__,
            "content": message.content,
        }
        if getattr(message, "tool_calls", None):
            item["tool_calls"] = message.tool_calls
        if getattr(message, "name", None):
            item["name"] = message.name
        if getattr(message, "tool_call_id", None):
            item["tool_call_id"] = message.tool_call_id
        serialized.append(item)
    return serialized


def iter_sse_events(graph, payload: dict[str, Any] | None, thread_id: str) -> Iterator[dict[str, Any]]:
    config = thread_config(thread_id)
    yield {"event": "step", "data": {"node": "start", "thread_id": thread_id}}
    for event in graph.stream(payload, config, stream_mode=["updates", "messages"]):
        mode, chunk = event if isinstance(event, tuple) else ("updates", event)
        if mode == "messages":
            message, meta = chunk if isinstance(chunk, tuple) else (chunk, {})
            text = ""
            if isinstance(message, AIMessage) or message.__class__.__name__.endswith("Chunk"):
                content = getattr(message, "content", "")
                text = content if isinstance(content, str) else ""
            if text:
                yield {"event": "token", "data": {"text": text, "thread_id": thread_id}}
        elif mode == "updates" and isinstance(chunk, dict):
            for node, update in chunk.items():
                yield {"event": "step", "data": {"node": node, "thread_id": thread_id}}
                messages = []
                if isinstance(update, dict):
                    messages = update.get("messages") or []
                for message in messages:
                    calls = getattr(message, "tool_calls", None) or []
                    for call in calls:
                        yield {
                            "event": "tool_start",
                            "data": {
                                "name": call.get("name"),
                                "args": call.get("args"),
                                "id": call.get("id"),
                                "thread_id": thread_id,
                            },
                        }
                    if message.__class__.__name__ == "ToolMessage":
                        content = message.content
                        yield {
                            "event": "tool_end",
                            "data": {
                                "name": getattr(message, "name", None),
                                "content": content if isinstance(content, str) else str(content),
                                "tool_call_id": getattr(message, "tool_call_id", None),
                                "thread_id": thread_id,
                            },
                        }
    status = snapshot_status(graph, thread_id)
    if status["interrupted"]:
        yield {"event": "interrupt", "data": status}
    else:
        yield {"event": "done", "data": status}
