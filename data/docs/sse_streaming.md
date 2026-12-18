# Server-sent events

The FastAPI server emits SSE events named token, step, tool_start, tool_end,
interrupt, and done. Token events carry partial model text. Step events mark
graph node boundaries. Tool events include the tool name and a short argument
summary.

Clients should keep the `thread_id` from the first response. Later messages on
the same thread reuse checkpointed memory. If a run pauses for approval, the
stream ends with an `interrupt` event instead of `done`.

A non-streaming `POST /chat` path is also available for simple clients. It
returns the final answer or the pending approval payload as JSON.
