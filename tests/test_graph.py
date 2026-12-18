from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from research_agent.config import get_settings
from research_agent.graph import build_checkpointer, build_graph, snapshot_status, thread_config
from research_agent.llm import ScriptedChatModel
from research_agent.runtime import collect_tool_names, invoke_turn


def _graph(responses, hitl=False, max_steps=None, max_retries=None):
    settings = get_settings()
    if max_steps is not None:
        settings.max_steps = max_steps
    if max_retries is not None:
        settings.max_tool_retries = max_retries
    llm = ScriptedChatModel(responses=responses)
    return build_graph(
        llm=llm,
        settings=settings,
        checkpointer=build_checkpointer(settings, memory=True),
        hitl_enabled=hitl,
    )


def test_sql_tool_roundtrip_and_memory():
    graph = _graph(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "sql_query",
                        "args": {"query": "SELECT COUNT(*) AS n FROM Track"},
                        "id": "c1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="There are 3503 tracks."),
            AIMessage(content="You asked about tracks earlier; the count is 3503."),
        ]
    )
    first = invoke_turn(graph, "How many tracks?", "thread-mem")
    assert first["interrupted"] is False
    assert "3503" in first["final_answer"]
    second = invoke_turn(graph, "What did I ask?", "thread-mem")
    snap = graph.get_state(thread_config("thread-mem"))
    humans = [m for m in snap.values["messages"] if isinstance(m, HumanMessage)]
    assert len(humans) >= 2
    assert "3503" in second["final_answer"]


def test_retry_on_empty_sql():
    graph = _graph(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "sql_query",
                        "args": {"query": "SELECT Name FROM Artist WHERE Name = 'No Such Artist'"},
                        "id": "c1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "sql_query",
                        "args": {"query": "SELECT COUNT(*) AS n FROM Artist"},
                        "id": "c2",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Artist count is 275."),
        ],
        max_retries=2,
    )
    status = invoke_turn(graph, "Find an artist", "thread-retry")
    assert status["retry_count"] >= 1
    assert "275" in status["final_answer"]
    assert collect_tool_names(graph, "thread-retry").count("sql_query") == 2


def test_max_steps_guard():
    looping = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "sql_query",
                "args": {"query": "SELECT COUNT(*) AS n FROM Track"},
                "id": "loop",
                "type": "tool_call",
            }
        ],
    )
    graph = _graph([looping, looping, looping, looping, looping], max_steps=2)
    status = invoke_turn(graph, "loop please", "thread-steps")
    assert status["step_count"] >= 2
    snap = graph.get_state(thread_config("thread-steps"))
    text = " ".join(
        m.content if isinstance(m.content, str) else "" for m in snap.values["messages"]
    )
    assert "max_steps" in text or status["final_answer"]


def test_status_helper_on_fresh_thread():
    graph = _graph([AIMessage(content="hello")])
    status = snapshot_status(graph, "missing")
    assert status["message_count"] == 0
    assert status["interrupted"] is False
