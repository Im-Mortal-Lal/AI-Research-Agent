# AI Research Agent

A multi-tool research agent: LangGraph decides when to search the web, query
the Chinook sample database, run sandboxed Python, or retrieve local notes.
The same graph is exposed over FastAPI with SSE streaming, thread memory, and
optional human approval before `python_exec` runs.

## Tech Stack

- Python 3.11+
- LangGraph `StateGraph`, `ToolNode`, SQLite / in-memory checkpointer
- OpenAI-compatible chat client (`gpt-4o-mini` by default; Gemini or Ollama via base URL)
- Deterministic mock LLM for offline tests
- FastAPI + Server-Sent Events
- Static chat UI served from the same FastAPI process
- Tavily with DuckDuckGo fallback
- FAISS + local TF-IDF / TruncatedSVD retrieval
- SQLite (Chinook, read-only)
- pytest, Docker

## Architecture

```mermaid
flowchart TD
    client[CLI or FastAPI client] --> api[FastAPI SSE /chat]
    api --> agent[LangGraph agent]
    agent -->|tool calls| route{Sensitive tool?}
    route -->|web_search / sql_query / doc_search| safe[safe_tools]
    route -->|python_exec and HITL on| pause[interrupt_before sensitive_tools]
    pause -->|POST /threads/id/resume| sensitive[sensitive_tools]
    route -->|python_exec and HITL off| sensitive
    safe --> reflect[reflect and retry]
    sensitive --> reflect
    reflect --> agent
    agent -->|final answer| client
    agent --> ckpt[(thread_id checkpoint)]
```

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
[docs/TOOLS_AND_HITL.md](docs/TOOLS_AND_HITL.md),
[docs/EVALUATION.md](docs/EVALUATION.md).

## Results

The live 50-task run below is a local Ollama evaluation with `llama3.2:latest`.
`results/live_eval.json` records the provider as `ollama`. Web search used the
DuckDuckGo fallback because no Tavily key was set. gpt-4o-mini and Gemini have
not been measured.

| Check | Measured | Result |
| --- | --- | --- |
| pytest unit + integration suite | yes | 50 passed, 0 failed |
| Eval dataset schema (50 tasks, 5 categories) | yes | valid |
| Ollama `llama3.2:latest` task success rate | yes | 76.0% |
| Ollama `llama3.2:latest` tool-call accuracy | yes | 84.0% |
| Ollama `llama3.2:latest` average latency | yes | 16.28 s |
| Ollama `llama3.2:latest` estimated token cost | yes | $0.00 |
| Mock LLM 50-task self-check: task success rate | yes | 1.00 |
| Mock LLM 50-task self-check: tool-call accuracy | yes | 1.00 |
| Mock LLM 50-task self-check: average latency | yes | 0.3025 s |
| Mock LLM 50-task self-check: estimated token cost | yes | $0.00 |
| gpt-4o-mini 50-task eval | no | not yet measured; requires `OPENAI_API_KEY` |
| Gemini 50-task eval | no | not yet measured; requires `GEMINI_API_KEY` |
| Docker image build | no | Docker was not available on the verification VM |

The Ollama figures are 38 of 50 tasks passing the keyword check and 42 of 50
calling every expected tool. Average latency in the result file is 16.2763
seconds, shown above as 16.28 s. Estimated cost is $0.00 because the run was
local. Per-category scores are in `results/live_eval.json`.

The mock rows come from `python -m research_agent.eval --mock`. The mock
planner issues the expected tools and then echoes the tool payload, so a
perfect mock score is a harness check, not a live model score. Full mock
output is in `results/mock_eval.json`. Local tool and pytest notes are in
`results/local_verification.json`.

## Repository layout

```
src/research_agent/     agent, tools, API, eval runner, static UI
data/chinook.sqlite     bundled Chinook database
data/docs/              local retrieval corpus
eval/tasks.jsonl        50-task evaluation set
tests/                  unit and integration tests
docs/                   architecture, tools/HITL, evaluation
results/                measured local checks and eval output
```

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Offline mock run:

```bash
LLM_PROVIDER=mock HITL_ENABLED=false python -m research_agent "How many tracks are in Chinook?"
```

With OpenAI:

```bash
export OPENAI_API_KEY=sk-...
export LLM_PROVIDER=openai
python -m research_agent --no-hitl "How many albums does AC/DC have?"
```

Gemini or Ollama:

```bash
export LLM_PROVIDER=gemini
export GEMINI_API_KEY=...
# or
export LLM_PROVIDER=ollama
export OLLAMA_BASE_URL=http://localhost:11434/v1
```

### FastAPI, UI, and SSE

```bash
uvicorn research_agent.api:app --reload --port 8000
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/). The chat UI is served
by the same process. No Node build step is required. The page streams
`POST /chat`, shows tool traces, and pauses for approval when `python_exec`
is pending.

For a local UI pass without a paid key:

```bash
LLM_PROVIDER=mock uvicorn research_agent.api:app --reload --port 8000
```

```bash
curl -N -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"How many tracks are in Chinook?","thread_id":"demo","stream":true}'
```

Reuse `thread_id` to keep conversation memory. `GET /threads/demo` returns the
checkpointed history. `GET /threads` lists threads created in this process.
`GET /config` returns the active provider, model, and HITL flag.

### HITL approve / resume

With `HITL_ENABLED=true`, a `python_exec` call pauses the graph.

```bash
curl -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Use Python to compute factorial of 10","thread_id":"hitl-demo"}'

curl -X POST http://localhost:8000/threads/hitl-demo/resume \
  -H 'Content-Type: application/json' \
  -d '{"approved": true}'
```

Reject with `{"approved": false, "note": "skip sandbox"}`.

### Docker

```bash
cp .env.example .env
docker compose up --build
```

### Tests and the 50-task eval

```bash
pytest
python -m research_agent.eval --dry-run
python -m research_agent.eval --mock
# live run, only after setting a provider key:
python -m research_agent.eval
```

## License

MIT. Copyright (c) 2026 Koturu Lalit Mohan ([Im-Mortal-Lal](https://github.com/Im-Mortal-Lal)).
Chinook sample data is also MIT; see `data/CHINOOK_NOTICE.md`.
