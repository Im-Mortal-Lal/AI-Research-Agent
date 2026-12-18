"""FastAPI app with SSE streaming, thread memory, HITL resume, and the chat UI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from research_agent.config import Settings, get_settings
from research_agent.graph import build_graph, snapshot_status
from research_agent.observability import RunLogger, configure_tracing
from research_agent.runtime import (
    invoke_turn,
    iter_sse_events,
    new_thread_id,
    resume_turn,
    serialize_messages,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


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


def _active_model(settings: Settings) -> str:
    provider = (settings.llm_provider or "openai").lower()
    if provider == "mock":
        return "mock"
    if provider == "gemini":
        return settings.gemini_model
    if provider == "ollama":
        return settings.ollama_model
    return settings.openai_model or "gpt-4o-mini"


def _touch_thread(registry: dict[str, dict[str, Any]], thread_id: str, title: str | None = None) -> None:
    now = datetime.now(timezone.utc).isoformat()
    current = registry.get(thread_id) or {
        "thread_id": thread_id,
        "title": title or "Untitled thread",
        "created_at": now,
    }
    if title and (not current.get("title") or current.get("title") == "Untitled thread"):
        current["title"] = title
    current["updated_at"] = now
    registry[thread_id] = current


def create_app(graph=None) -> FastAPI:
    settings = get_settings()
    configure_tracing(settings)
    compiled = graph or build_graph(settings=settings)
    logger = RunLogger()

    app = FastAPI(title="AI Research Agent", version="0.1.0")
    app.state.graph = compiled
    app.state.logger = logger
    app.state.threads = {}

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "hitl_enabled": settings.hitl_enabled,
            "provider": settings.llm_provider,
        }

    @app.get("/config")
    def config() -> dict[str, Any]:
        return {
            "provider": settings.llm_provider,
            "model": _active_model(settings),
            "hitl_enabled": settings.hitl_enabled,
            "max_steps": settings.max_steps,
            "sensitive_tools": list(settings.sensitive_tools),
        }

    @app.get("/threads")
    def list_threads() -> dict[str, Any]:
        threads = sorted(
            app.state.threads.values(),
            key=lambda item: item.get("updated_at") or "",
            reverse=True,
        )
        return {"threads": threads}

    @app.post("/chat")
    def chat(body: ChatRequest):
        thread_id = body.thread_id or new_thread_id()
        title = body.message.strip().replace("\n", " ")[:72]
        _touch_thread(app.state.threads, thread_id, title=title)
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
        if thread_id in app.state.threads:
            status["title"] = app.state.threads[thread_id].get("title")
        return status

    @app.post("/threads/{thread_id}/resume")
    def resume(thread_id: str, body: ResumeRequest):
        status = snapshot_status(compiled, thread_id)
        if not status["interrupted"]:
            raise HTTPException(status_code=409, detail="thread is not waiting for approval")
        _touch_thread(app.state.threads, thread_id)
        if body.stream:
            def generate():
                from research_agent.graph import reject_pending_tools

                if not body.approved:
                    reject_pending_tools(compiled, thread_id, note=body.note)
                logger.write("resume", thread_id=thread_id, approved=body.approved)
                for item in iter_sse_events(compiled, None, thread_id):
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

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    return app


app = create_app()


def run() -> None:
    import uvicorn

    uvicorn.run("research_agent.api:app", host="0.0.0.0", port=8000, reload=False)
