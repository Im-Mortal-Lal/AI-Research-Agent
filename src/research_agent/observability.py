"""LangSmith tracing flags and local JSONL run logs."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research_agent.config import Settings, get_settings


def configure_tracing(settings: Settings | None = None) -> bool:
    """Enable LangSmith tracing when an API key is present. Returns True if enabled."""
    settings = settings or get_settings()
    key = (
        settings.langsmith_api_key
        or settings.langchain_api_key
        or os.getenv("LANGSMITH_API_KEY")
        or os.getenv("LANGCHAIN_API_KEY")
        or ""
    )
    if not key:
        return False
    os.environ.setdefault("LANGCHAIN_API_KEY", key)
    os.environ.setdefault("LANGSMITH_API_KEY", key)
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ.setdefault("LANGCHAIN_PROJECT", settings.langchain_project)
    os.environ.setdefault("LANGSMITH_PROJECT", settings.langchain_project)
    return True


def tracing_enabled() -> bool:
    return os.getenv("LANGCHAIN_TRACING_V2", "").lower() in {"1", "true", "yes"}


class RunLogger:
    def __init__(self, path: Path | None = None) -> None:
        settings = get_settings()
        self.path = path or settings.run_log_file
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **payload: Any) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **payload,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
