from __future__ import annotations

import json
import sqlite3

from research_agent.config import get_settings
from research_agent.tools.sql_query import run_sql, sql_query, validate_sql


def test_select_count_tracks():
    payload = run_sql("SELECT COUNT(*) AS n FROM Track")
    assert payload["ok"] is True
    assert payload["rows"][0][0] == 3503


def test_with_query_allowed():
    payload = run_sql(
        "WITH usa AS (SELECT * FROM Customer WHERE Country = 'USA') "
        "SELECT COUNT(*) AS n FROM usa"
    )
    assert payload["ok"] is True
    assert payload["rows"][0][0] == 13


def test_rejects_writes_and_multistatement():
    assert validate_sql("DELETE FROM Track") is not None
    assert validate_sql("INSERT INTO Artist(Name) VALUES ('x')") is not None
    assert validate_sql("DROP TABLE Track") is not None
    assert validate_sql("SELECT 1; SELECT 2") is not None
    payload = run_sql("UPDATE Track SET Name = 'x'")
    assert payload["ok"] is False


def test_readonly_connection_cannot_write():
    path = get_settings().chinook_path
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        try:
            conn.execute("CREATE TABLE hack(x INT)")
            conn.commit()
            raised = False
        except sqlite3.Error:
            raised = True
        assert raised
    finally:
        conn.close()


def test_tool_wrapper_returns_json_and_schema_in_description():
    raw = sql_query.invoke({"query": "SELECT Name FROM Genre WHERE Name = 'Rock'"})
    payload = json.loads(raw)
    assert payload["ok"] is True
    assert payload["rows"][0][0] == "Rock"
    assert "CREATE TABLE" in sql_query.description
    assert "Track" in sql_query.description


def test_empty_result_flag():
    payload = run_sql("SELECT Name FROM Artist WHERE Name = 'Definitely Not An Artist'")
    assert payload["ok"] is True
    assert payload["empty"] is True
