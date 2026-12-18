# Architecture

The research agent is a LangGraph loop around one chat model and four tools.
A user message enters the `agent` node. If the model returns tool calls, the
graph routes to `safe_tools` or `sensitive_tools`. Tool output goes through
`reflect`, then back to `agent` until the model answers or a guard stops the run.

```mermaid
flowchart TD
    user[User message] --> api[FastAPI / CLI]
    api --> agent[agent node]
    agent -->|no tool calls| done[Final answer]
    agent -->|safe tools| safe[safe_tools]
    agent -->|python_exec| hitl{HITL enabled?}
    hitl -->|yes| pause[interrupt_before sensitive_tools]
    pause -->|approve| sensitive[sensitive_tools]
    pause -->|reject| deny[denial ToolMessage]
    hitl -->|no| sensitive
    safe --> reflect[reflect]
    sensitive --> reflect
    deny --> reflect
    reflect -->|retry or continue| agent
    reflect -->|max_steps| done
```

## State and memory

Each conversation is keyed by `thread_id`. The checkpointer stores messages,
step counts, and retry counts. The API uses SQLite by default
(`data/checkpoints.sqlite`). Tests use an in-memory saver.

A follow-up message on the same thread is appended to the saved history. A new
`thread_id` starts empty.

## Model providers

`research_agent.llm.build_chat_model` returns an OpenAI-compatible client:

- `LLM_PROVIDER=openai` uses `OPENAI_API_KEY` and `gpt-4o-mini` by default
- `LLM_PROVIDER=gemini` points `ChatOpenAI` at the Gemini OpenAI-compatible URL
- `LLM_PROVIDER=ollama` points at a local Ollama `/v1` endpoint
- `LLM_PROVIDER=mock` uses a deterministic stand-in for offline tests

## Guards

`max_steps` caps agent turns for one user message. `max_tool_retries` caps how
many times `reflect` will inject a structured retry hint after a tool error or
empty payload.

## Observability

If `LANGCHAIN_API_KEY` or `LANGSMITH_API_KEY` is set, tracing is turned on.
Every run also appends JSON lines to `logs/runs.jsonl`.
