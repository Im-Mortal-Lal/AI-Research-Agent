from __future__ import annotations

from langchain_core.messages import AIMessage

from research_agent.config import get_settings
from research_agent.graph import build_checkpointer, build_graph
from research_agent.llm import ScriptedChatModel
from research_agent.runtime import invoke_turn, resume_turn


def _hitl_graph(responses):
    settings = get_settings()
    llm = ScriptedChatModel(responses=responses)
    return build_graph(
        llm=llm,
        settings=settings,
        checkpointer=build_checkpointer(settings, memory=True),
        hitl_enabled=True,
    )


def test_python_exec_interrupts_and_resumes_on_approve():
    graph = _hitl_graph(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "python_exec",
                        "args": {"code": "print(2+2)"},
                        "id": "p1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The sandbox printed 4."),
        ]
    )
    status = invoke_turn(graph, "run python", "hitl-approve")
    assert status["interrupted"] is True
    assert status["pending_tool_calls"][0]["name"] == "python_exec"
    resumed = resume_turn(graph, "hitl-approve", approved=True)
    assert resumed["interrupted"] is False
    assert "4" in resumed["final_answer"]


def test_reject_skips_sandbox_and_returns_to_model():
    graph = _hitl_graph(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "python_exec",
                        "args": {"code": "print('should-not-run')"},
                        "id": "p1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The reviewer rejected python_exec."),
        ]
    )
    status = invoke_turn(graph, "run python", "hitl-reject")
    assert status["interrupted"] is True
    resumed = resume_turn(graph, "hitl-reject", approved=False, note="not needed")
    assert resumed["interrupted"] is False
    assert "rejected" in resumed["final_answer"].lower()
    snap = graph.get_state({"configurable": {"thread_id": "hitl-reject"}})
    blob = " ".join(str(m.content) for m in snap.values["messages"])
    assert "should-not-run" not in blob
    assert "REJECTED" in blob


def test_safe_sql_does_not_interrupt():
    graph = _hitl_graph(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "sql_query",
                        "args": {"query": "SELECT COUNT(*) AS n FROM Genre"},
                        "id": "s1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="There are 25 genres."),
        ]
    )
    status = invoke_turn(graph, "genre count", "hitl-safe")
    assert status["interrupted"] is False
    assert "25" in status["final_answer"]
