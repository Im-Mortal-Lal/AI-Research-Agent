"""FastAPI app with SSE streaming, thread memory, and HITL resume."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from research_agent.config import get_settings
from research_agent.graph import build_graph, snapshot_status
from research_agent.observability import RunLogger, configure_tracing
from research_agent.runtime import (
    invoke_turn,
    iter_sse_events,
    new_thread_id,
    resume_turn,
    serialize_messages,
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    thread_id: str | None = None
    stream: bool = False


class ResumeRequest(BaseModel):
    approved: bool
    note: str = ""
    stream: bool = False


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def create_app(graph=None) -> FastAPI:
    settings = get_settings()
    configure_tracing(settings)
    compiled = graph or build_graph(settings=settings)
    logger = RunLogger()

    app = FastAPI(title="AI Research Agent", version="0.1.0")
    app.state.graph = compiled
    app.state.logger = logger

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "hitl_enabled": settings.hitl_enabled,
            "provider": settings.llm_provider,
        }

    @app.post("/chat")
    def chat(body: ChatRequest):
        thread_id = body.thread_id or new_thread_id()
        if body.stream:
            def generate():
                from research_agent.runtime import initial_state

                for item in iter_sse_events(compiled, initial_state(body.message), thread_id):
                    yield _sse(item["event"], item["data"])

            return StreamingResponse(generate(), media_type="text/event-stream")
        status = invoke_turn(compiled, body.message, thread_id, logger=logger)
        return status

    @app.get("/threads/{thread_id}")
    def get_thread(thread_id: str) -> dict[str, Any]:
        status = snapshot_status(compiled, thread_id)
        status["messages"] = serialize_messages(compiled, thread_id)
        return status

    @app.post("/threads/{thread_id}/resume")
    def resume(thread_id: str, body: ResumeRequest):
        status = snapshot_status(compiled, thread_id)
        if not status["interrupted"]:
            raise HTTPException(status_code=409, detail="thread is not waiting for approval")
        if body.stream:
            def generate():
                from research_agent.graph import reject_pending_tools, thread_config

                if body.approved:
                    payload = None
                else:
                    reject_pending_tools(compiled, thread_id, note=body.note)
                    payload = None
                logger.write("resume", thread_id=thread_id, approved=body.approved)
                for item in iter_sse_events(compiled, payload, thread_id):
                    yield _sse(item["event"], item["data"])

            return StreamingResponse(generate(), media_type="text/event-stream")
        try:
            return resume_turn(
                compiled,
                thread_id,
                approved=body.approved,
                note=body.note,
                logger=logger,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    return app


app = create_app()


def run() -> None:
    import uvicorn

    uvicorn.run("research_agent.api:app", host="0.0.0.0", port=8000, reload=False)
