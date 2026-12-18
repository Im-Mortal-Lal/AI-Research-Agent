"""LangGraph research agent with retries, step limits, and HITL interrupts."""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from research_agent.config import Settings, get_settings
from research_agent.observability import configure_tracing
from research_agent.state import AgentState
from research_agent.tools import ALL_TOOLS, SAFE_TOOLS, SENSITIVE_TOOLS

SYSTEM_PROMPT = """You are a careful research assistant with four tools:
- web_search: public web lookup
- sql_query: read-only Chinook music-store SQLite
- python_exec: sandboxed Python (sensitive; may require approval)
- doc_search: local technical notes with source citations

Use tools when they improve factual accuracy. If a tool errors or returns empty,
read the structured error and retry with a corrected call when that is useful.
Cite document sources and SQL figures in the final answer. Do not invent numbers.
"""


def parse_tool_payload(content: Any) -> dict[str, Any]:
    if isinstance(content, dict):
        return content
    text = content if isinstance(content, str) else str(content)
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    lowered = text.lower()
    failed = any(token in lowered for token in ("error", "timed out", "traceback", "denied"))
    empty = not text.strip()
    return {"ok": not failed, "empty": empty, "error": text if failed else None, "raw": text}


def tool_payload_failed(payload: dict[str, Any]) -> bool:
    if payload.get("ok") is False:
        return True
    if payload.get("empty") is True:
        return True
    if payload.get("error"):
        return True
    return False


def last_ai_tool_calls(messages: list[Any]) -> list[dict[str, Any]]:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.tool_calls:
            return list(message.tool_calls)
    return []


def pending_sensitive_calls(messages: list[Any], sensitive: tuple[str, ...]) -> list[dict[str, Any]]:
    return [call for call in last_ai_tool_calls(messages) if call.get("name") in sensitive]


def build_checkpointer(settings: Settings | None = None, memory: bool = False):
    settings = settings or get_settings()
    if memory or settings.checkpoint_backend == "memory":
        return MemorySaver()
    settings.checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(settings.checkpoint_file), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def build_graph(
    llm: BaseChatModel | None = None,
    settings: Settings | None = None,
    checkpointer: Any | None = None,
    hitl_enabled: bool | None = None,
):
    settings = settings or get_settings()
    configure_tracing(settings)
    if llm is None:
        from research_agent.llm import build_chat_model

        llm = build_chat_model(settings)
    hitl = settings.hitl_enabled if hitl_enabled is None else hitl_enabled
    model = llm.bind_tools(ALL_TOOLS)
    safe_node = ToolNode(ALL_TOOLS, handle_tool_errors=True)
    sensitive_node = ToolNode(ALL_TOOLS, handle_tool_errors=True)

    def agent_node(state: AgentState) -> dict[str, Any]:
        steps = int(state.get("step_count") or 0) + 1
        if state.get("halted") or steps > settings.max_steps:
            return {
                "messages": [
                    AIMessage(
                        content=(
                            f"Stopped after reaching the max_steps limit "
                            f"({settings.max_steps})."
                        )
                    )
                ],
                "step_count": steps,
                "halted": True,
            }
        messages = [SystemMessage(content=SYSTEM_PROMPT), *list(state.get("messages") or [])]
        response = model.invoke(messages)
        return {"messages": [response], "step_count": steps, "halted": False}

    def reflect_node(state: AgentState) -> dict[str, Any]:
        messages = list(state.get("messages") or [])
        recent_tools: list[ToolMessage] = []
        for message in reversed(messages):
            if isinstance(message, ToolMessage):
                recent_tools.append(message)
                continue
            break
        recent_tools.reverse()
        failures = []
        trace = list(state.get("tool_trace") or [])
        for message in recent_tools:
            payload = parse_tool_payload(message.content)
            name = getattr(message, "name", None) or "tool"
            trace.append({"name": name, "ok": payload.get("ok", True), "empty": payload.get("empty", False)})
            if tool_payload_failed(payload):
                failures.append(
                    {
                        "tool": name,
                        "error": payload.get("error") or "empty result",
                        "payload": payload,
                    }
                )
        update: dict[str, Any] = {"tool_trace": trace}
        retries = int(state.get("retry_count") or 0)
        if failures and retries < settings.max_tool_retries:
            hint = {
                "type": "tool_retry",
                "retry": retries + 1,
                "max_tool_retries": settings.max_tool_retries,
                "failures": failures,
                "instruction": (
                    "A tool failed or returned empty. Read the structured error "
                    "and retry with corrected arguments if that can still help."
                ),
            }
            update["messages"] = [HumanMessage(content=json.dumps(hint, default=str))]
            update["retry_count"] = retries + 1
            update["last_error"] = json.dumps(failures, default=str)
        elif failures:
            update["last_error"] = json.dumps(failures, default=str)
        else:
            update["last_error"] = None
        if int(state.get("step_count") or 0) >= settings.max_steps:
            update["halted"] = True
            stop = AIMessage(
                content=(
                    f"Stopped after reaching the max_steps limit "
                    f"({settings.max_steps})."
                )
            )
            update["messages"] = list(update.get("messages") or []) + [stop]
        return update

    def route_after_agent(state: AgentState) -> Literal["safe_tools", "sensitive_tools", "__end__"]:
        if state.get("halted"):
            return END
        messages = list(state.get("messages") or [])
        if not messages:
            return END
        last = messages[-1]
        calls = getattr(last, "tool_calls", None) or []
        if not calls:
            return END
        sensitive_names = set(settings.sensitive_tools)
        if any(call.get("name") in sensitive_names for call in calls):
            return "sensitive_tools"
        return "safe_tools"

    def route_after_reflect(state: AgentState) -> Literal["agent", "__end__"]:
        if state.get("halted"):
            return END
        if int(state.get("step_count") or 0) >= settings.max_steps:
            return END
        return "agent"

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("safe_tools", safe_node)
    builder.add_node("sensitive_tools", sensitive_node)
    builder.add_node("reflect", reflect_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "safe_tools": "safe_tools",
            "sensitive_tools": "sensitive_tools",
            END: END,
        },
    )
    builder.add_edge("safe_tools", "reflect")
    builder.add_edge("sensitive_tools", "reflect")
    builder.add_conditional_edges(
        "reflect",
        route_after_reflect,
        {"agent": "agent", END: END},
    )

    interrupt_before = ["sensitive_tools"] if hitl else None
    if checkpointer is None:
        checkpointer = build_checkpointer(settings)
    return builder.compile(checkpointer=checkpointer, interrupt_before=interrupt_before)


def thread_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def snapshot_status(graph, thread_id: str) -> dict[str, Any]:
    snap = graph.get_state(thread_config(thread_id))
    messages = list(snap.values.get("messages") or []) if snap.values else []
    pending = []
    if snap.next:
        pending = last_ai_tool_calls(messages)
    interrupted = bool(snap.next) and "sensitive_tools" in snap.next
    final = ""
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.content and not message.tool_calls:
            final = message.content if isinstance(message.content, str) else str(message.content)
            break
    return {
        "thread_id": thread_id,
        "next": list(snap.next) if snap.next else [],
        "interrupted": interrupted,
        "pending_tool_calls": pending,
        "final_answer": final,
        "message_count": len(messages),
        "step_count": (snap.values or {}).get("step_count", 0),
        "retry_count": (snap.values or {}).get("retry_count", 0),
    }


def reject_pending_tools(graph, thread_id: str, note: str = "") -> None:
    config = thread_config(thread_id)
    snap = graph.get_state(config)
    messages = list(snap.values.get("messages") or [])
    calls = last_ai_tool_calls(messages)
    denials = []
    reason = note.strip() or "no reason given"
    for call in calls:
        denials.append(
            ToolMessage(
                content=json.dumps(
                    {
                        "ok": False,
                        "empty": True,
                        "error": f"REJECTED by human reviewer: {reason}",
                    }
                ),
                tool_call_id=call.get("id") or "rejected",
                name=call.get("name") or "tool",
            )
        )
    graph.update_state(config, {"messages": denials}, as_node="sensitive_tools")
