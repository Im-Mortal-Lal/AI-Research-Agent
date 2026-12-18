from __future__ import annotations

import json
import os

from research_agent.observability import RunLogger, configure_tracing


def test_jsonl_logger(tmp_path):
    path = tmp_path / "runs.jsonl"
    logger = RunLogger(path)
    logger.write("run_start", thread_id="abc", message="hi")
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    record = json.loads(lines[0])
    assert record["event"] == "run_start"
    assert record["thread_id"] == "abc"


def test_tracing_off_without_key(monkeypatch):
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    from research_agent.config import Settings

    settings = Settings(LANGCHAIN_API_KEY="", LANGSMITH_API_KEY="")
    assert configure_tracing(settings) is False


def test_tracing_on_with_langsmith_key(monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-test")
    from research_agent.config import Settings

    settings = Settings(LANGSMITH_API_KEY="ls-test")
    assert configure_tracing(settings) is True
    assert os.environ.get("LANGCHAIN_TRACING_V2") == "true"
