"""Read-only Chinook SQL tool."""

from __future__ import annotations

import json
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

from langchain_core.tools import tool

from research_agent.config import get_settings

FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|"
    r"PRAGMA|VACUUM|REINDEX|GRANT|REVOKE|TRUNCATE|INTO|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)
ALLOWED_START = re.compile(r"^\s*(WITH|SELECT)\b", re.IGNORECASE)


@lru_cache(maxsize=1)
def load_schema_ddl() -> str:
    path = get_settings().schema_path
    if path.exists():
        return path.read_text(encoding="utf-8")
    return _schema_from_db(get_settings().chinook_path)


def _schema_from_db(db_path: Path) -> str:
    uri = f"file:{db_path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name"
        ).fetchall()
    return "\n".join(row[0] for row in rows)


def validate_sql(query: str) -> str | None:
    stripped = query.strip().rstrip(";")
    if not stripped:
        return "empty query"
    if ";" in stripped:
        return "multiple statements are not allowed"
    if not ALLOWED_START.match(stripped):
        return "only SELECT and WITH queries are allowed"
    if FORBIDDEN.search(stripped):
        return "query contains a forbidden keyword"
    return None


def run_sql(query: str, db_path: Path | None = None, row_limit: int = 50) -> dict:
    settings = get_settings()
    db_path = db_path or settings.chinook_path
    error = validate_sql(query)
    if error:
        return {"ok": False, "empty": True, "error": error, "rows": [], "columns": []}
    if not db_path.exists():
        return {
            "ok": False,
            "empty": True,
            "error": f"database not found: {db_path}",
            "rows": [],
            "columns": [],
        }

    uri = f"file:{db_path.resolve()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
        try:
            conn.execute("PRAGMA query_only = ON")
            cursor = conn.execute(query)
            columns = [item[0] for item in cursor.description] if cursor.description else []
            fetched = cursor.fetchmany(row_limit + 1)
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return {
            "ok": False,
            "empty": True,
            "error": str(exc),
            "rows": [],
            "columns": [],
        }

    truncated = len(fetched) > row_limit
    rows = [list(row) for row in fetched[:row_limit]]
    return {
        "ok": True,
        "empty": len(rows) == 0,
        "error": None,
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
    }


def _tool_description() -> str:
    schema = load_schema_ddl()
    return (
        "Run a read-only SQL query against the bundled Chinook music-store "
        "SQLite database. Only SELECT and WITH statements are allowed. "
        "The connection is opened with mode=ro.\n\n"
        f"Schema DDL:\n{schema}"
    )


@tool("sql_query", description=_tool_description())
def sql_query(query: str) -> str:
    """Query the read-only Chinook SQLite database."""
    return json.dumps(run_sql(query), ensure_ascii=False, default=str)
