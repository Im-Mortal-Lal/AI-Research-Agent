# LangGraph control flow

The agent is a LangGraph `StateGraph` with an `agent` node, two tool nodes, and
a `reflect` node. The model is bound to four tools: `web_search`, `python_exec`,
`sql_query`, and `doc_search`. Safe tools run in `safe_tools`. `python_exec`
runs in `sensitive_tools`.

The research agent stores conversation state under a thread_id and resumes
interrupted runs from the same checkpoint. Production uses a SQLite
checkpointer. Tests use an in-memory saver.

A hard `max_steps` guard stops the loop if the model keeps calling tools. The
default limit is 12 agent turns per user message.
