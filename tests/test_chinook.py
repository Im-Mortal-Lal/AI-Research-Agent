from __future__ import annotations

import sqlite3

from research_agent.config import get_settings


def test_chinook_file_exists_and_counts():
    path = get_settings().chinook_path
    assert path.exists()
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        for name in (
            "Artist",
            "Album",
            "Track",
            "Genre",
            "Customer",
            "Invoice",
            "Employee",
            "Playlist",
        ):
            assert name in tables
        assert conn.execute("SELECT COUNT(*) FROM Track").fetchone()[0] == 3503
        assert conn.execute("SELECT COUNT(*) FROM Album").fetchone()[0] == 347
        assert conn.execute("SELECT COUNT(*) FROM Artist").fetchone()[0] == 275
    finally:
        conn.close()


def test_schema_ddl_is_bundled():
    schema = get_settings().schema_path.read_text(encoding="utf-8")
    assert "CREATE TABLE [Track]" in schema
    assert "CREATE TABLE [Invoice]" in schema
