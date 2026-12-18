from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("RESEARCH_AGENT_ROOT", str(ROOT))
os.environ.setdefault("LLM_PROVIDER", "mock")
os.environ.setdefault("HITL_ENABLED", "true")
os.environ.setdefault("CHECKPOINT_BACKEND", "memory")
os.environ.setdefault("RUN_LOG_PATH", str(ROOT / "logs" / "test_runs.jsonl"))


@pytest.fixture(autouse=True)
def _reset_caches():
    from research_agent.config import reset_settings_cache
    from research_agent.tools.doc_search import reset_index_cache
    from research_agent.tools.sql_query import load_schema_ddl

    reset_settings_cache()
    reset_index_cache()
    load_schema_ddl.cache_clear()
    yield
    reset_settings_cache()
    reset_index_cache()
