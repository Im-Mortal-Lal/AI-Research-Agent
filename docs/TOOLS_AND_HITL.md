# Tools and human approval

## web_search

Calls Tavily when `TAVILY_API_KEY` is set. If Tavily fails, or if no key is
present, the tool falls back to DuckDuckGo. Network failures return JSON with
`ok: false` and an error string. The agent can retry with a different query.

## python_exec

Runs the snippet in a child process started with `python -I`. The child gets a
stripped environment, a 5 second default timeout, an 8000 character output cap,
and an import allow-list. `socket`, `os`, `subprocess`, and similar modules are
blocked. The parent kills the child if the timeout expires.

This is the sensitive tool. With `HITL_ENABLED=true`, the compiled graph uses
`interrupt_before=["sensitive_tools"]`. Safe tools do not pause.

## sql_query

Opens `data/chinook.sqlite` with `mode=ro` and `PRAGMA query_only=ON`. The tool
accepts only `SELECT` and `WITH` statements. Writes, DDL, `ATTACH`, and
multi-statement scripts are rejected. The tool description includes the Chinook
schema DDL.

## doc_search

Chunks the markdown files in `data/docs/`, embeds them with TF-IDF plus
TruncatedSVD (`random_state=0`), and searches a FAISS `IndexFlatIP`. Hits
include `source` and `citation` fields such as `faiss_notes.md#chunk-0`.
`sentence-transformers` is optional and unused by default.

## Approval flow

1. `POST /chat` with a question that leads to `python_exec`
2. The response or SSE stream reports `interrupted: true` and the pending calls
3. `POST /threads/{thread_id}/resume` with `{"approved": true}` or
   `{"approved": false, "note": "..."}`
4. Approval runs the sandbox. Rejection writes a denial tool message and
   returns control to the model

Eval runs disable HITL so the 50-task harness can finish unattended.
