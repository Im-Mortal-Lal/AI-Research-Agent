# Human approval for sensitive tools

python_exec is the sensitive tool and the graph compiles with
interrupt_before=['sensitive_tools'] when HITL is enabled. Safe tools such as
`sql_query` and `doc_search` do not pause.

When a run stops, `GET /threads/{thread_id}` shows the pending tool calls.
`POST /threads/{thread_id}/resume` continues the same checkpoint. An approval
lets the sandbox run. A rejection writes a tool message that the user denied
the call, then returns control to the model.

Eval runs set `HITL_ENABLED=false` or auto-approve so the 50-task harness can
finish without a person in the loop.
