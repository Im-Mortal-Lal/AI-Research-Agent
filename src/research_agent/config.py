"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def find_project_root() -> Path:
    env_root = os.getenv("RESEARCH_AGENT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    for candidate in [here.parent, *here.parents]:
        if (candidate / "data" / "chinook.sqlite").exists():
            return candidate
        if (candidate / "pyproject.toml").exists() and (candidate / "data").exists():
            return candidate
    return Path.cwd()


PROJECT_ROOT = find_project_root()
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = Field(default="openai", alias="LLM_PROVIDER")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    openai_base_url: str = Field(default="", alias="OPENAI_BASE_URL")

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.0-flash", alias="GEMINI_MODEL")
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai/",
        alias="GEMINI_BASE_URL",
    )

    ollama_model: str = Field(default="llama3.2", alias="OLLAMA_MODEL")
    ollama_base_url: str = Field(
        default="http://localhost:11434/v1", alias="OLLAMA_BASE_URL"
    )

    tavily_api_key: str = Field(default="", alias="TAVILY_API_KEY")

    hitl_enabled: bool = Field(default=True, alias="HITL_ENABLED")
    max_steps: int = Field(default=12, alias="MAX_STEPS")
    max_tool_retries: int = Field(default=2, alias="MAX_TOOL_RETRIES")
    python_exec_timeout: float = Field(default=5.0, alias="PYTHON_EXEC_TIMEOUT")
    python_exec_max_output: int = Field(default=8000, alias="PYTHON_EXEC_MAX_OUTPUT")

    checkpoint_backend: str = Field(default="sqlite", alias="CHECKPOINT_BACKEND")
    checkpoint_path: str = Field(
        default="data/checkpoints.sqlite", alias="CHECKPOINT_PATH"
    )

    doc_embeddings: str = Field(default="tfidf", alias="DOC_EMBEDDINGS")

    langchain_api_key: str = Field(default="", alias="LANGCHAIN_API_KEY")
    langsmith_api_key: str = Field(default="", alias="LANGSMITH_API_KEY")
    langchain_project: str = Field(
        default="ai-research-agent", alias="LANGCHAIN_PROJECT"
    )
    run_log_path: str = Field(default="logs/runs.jsonl", alias="RUN_LOG_PATH")

    eval_auto_approve: bool = Field(default=True, alias="EVAL_AUTO_APPROVE")

    @property
    def root(self) -> Path:
        return PROJECT_ROOT

    @property
    def chinook_path(self) -> Path:
        return self.root / "data" / "chinook.sqlite"

    @property
    def schema_path(self) -> Path:
        return self.root / "data" / "chinook_schema.sql"

    @property
    def docs_dir(self) -> Path:
        return self.root / "data" / "docs"

    @property
    def checkpoint_file(self) -> Path:
        path = Path(self.checkpoint_path)
        return path if path.is_absolute() else self.root / path

    @property
    def run_log_file(self) -> Path:
        path = Path(self.run_log_path)
        return path if path.is_absolute() else self.root / path

    @property
    def sensitive_tools(self) -> tuple[str, ...]:
        return ("python_exec",)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
