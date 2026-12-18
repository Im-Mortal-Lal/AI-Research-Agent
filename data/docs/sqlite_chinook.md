# Chinook SQL notes

The SQL tool opens the bundled Chinook database in read-only mode
(`mode=ro`). Only `SELECT` and `WITH` statements are accepted. Writes,
schema changes, `ATTACH`, and multi-statement scripts are rejected before
they reach SQLite.

The bundled Chinook snapshot contains 3503 tracks, 347 albums, and 275 artists.
It also has customers, invoices, employees, genres, and playlists for a
fictional digital music store.

The `sql_query` tool description includes the schema DDL so the model can see
table and column names without a separate schema lookup tool.
