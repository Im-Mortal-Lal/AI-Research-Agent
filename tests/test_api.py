from __future__ import annotations

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from research_agent.api import create_app
from research_agent.config import get_settings
from research_agent.graph import build_checkpointer, build_graph
from research_agent.llm import ScriptedChatModel


def _client(responses, hitl=True):
    settings = get_settings()
    graph = build_graph(
        llm=ScriptedChatModel(responses=responses),
        settings=settings,
        checkpointer=build_checkpointer(settings, memory=True),
        hitl_enabled=hitl,
    )
    return TestClient(create_app(graph=graph))


def test_health():
    client = _client([AIMessage(content="ok")], hitl=False)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_index_serves_chat_ui():
    client = _client([AIMessage(content="ok")], hitl=False)
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Research Agent" in response.text
    assert "/static/app.js" in response.text
    assert "/static/display.js" in response.text
    css = client.get("/static/app.css")
    js = client.get("/static/app.js")
    display = client.get("/static/display.js")
    icon = client.get("/static/favicon.svg")
    assert css.status_code == 200
    assert js.status_code == 200
    assert display.status_code == 200
    assert icon.status_code == 200
    assert "--red:" in css.text
    assert "prettyJson" not in js.text
    assert "displayAssistant" in display.text


def test_config_and_thread_list():
    client = _client([AIMessage(content="Listed thread answer.")], hitl=False)
    config = client.get("/config")
    assert config.status_code == 200
    payload = config.json()
    assert "provider" in payload
    assert "model" in payload
    assert "hitl_enabled" in payload
    assert "api_key" not in str(payload).lower()

    empty = client.get("/threads")
    assert empty.status_code == 200
    assert empty.json()["threads"] == []

    chat = client.post("/chat", json={"message": "hello threads", "thread_id": "api-list"})
    assert chat.status_code == 200
    listed = client.get("/threads").json()["threads"]
    assert listed[0]["thread_id"] == "api-list"
    assert "hello threads" in listed[0]["title"]


def test_chat_json_and_thread_memory():
    client = _client(
        [
            AIMessage(content="First answer."),
            AIMessage(content="Second answer on the same thread."),
        ],
        hitl=False,
    )
    first = client.post("/chat", json={"message": "hello", "thread_id": "api-1"})
    assert first.status_code == 200
    assert first.json()["final_answer"] == "First answer."
    second = client.post("/chat", json={"message": "again", "thread_id": "api-1"})
    assert second.json()["final_answer"] == "Second answer on the same thread."
    history = client.get("/threads/api-1")
    assert history.status_code == 200
    assert history.json()["message_count"] >= 4


def test_sse_stream_emits_token_and_done():
    client = _client([AIMessage(content="streamed reply")], hitl=False)
    with client.stream(
        "POST",
        "/chat",
        json={"message": "hello", "thread_id": "api-sse", "stream": True},
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())
    assert "event: token" in body
    assert "event: done" in body
    assert "streamed reply" in body


def test_hitl_interrupt_and_resume_endpoint():
    client = _client(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "python_exec",
                        "args": {"code": "print(9)"},
                        "id": "px",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Sandbox result was 9."),
        ],
        hitl=True,
    )
    paused = client.post("/chat", json={"message": "run code", "thread_id": "api-hitl"})
    assert paused.status_code == 200
    payload = paused.json()
    assert payload["interrupted"] is True
    resumed = client.post(
        "/threads/api-hitl/resume",
        json={"approved": True},
    )
    assert resumed.status_code == 200
    assert resumed.json()["interrupted"] is False
    assert "9" in resumed.json()["final_answer"]


def test_resume_without_interrupt_is_conflict():
    client = _client([AIMessage(content="done")], hitl=True)
    client.post("/chat", json={"message": "hi", "thread_id": "api-nohitl"})
    response = client.post("/threads/api-nohitl/resume", json={"approved": True})
    assert response.status_code == 409
