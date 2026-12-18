# Evaluation

`eval/tasks.jsonl` contains 50 tasks, 10 in each of these categories:

- `web_search`
- `sql_query`
- `python_exec`
- `doc_search`
- `multi_tool`

Each row has an id, category, question, expected tool names, a reference
answer, and keyword checks used by the scorer.

## Commands

```bash
python -m research_agent.eval --dry-run
python -m research_agent.eval --mock
python -m research_agent.eval
```

`--dry-run` validates the dataset and writes `results/eval_dry_run.json`.

`--mock` runs all 50 tasks with the deterministic mock LLM. Those numbers
measure the harness, tools, and mock planner. They are not gpt-4o-mini or
Gemini scores.

The live command needs a real provider key. If `OPENAI_API_KEY` is missing,
the runner writes `results/live_eval.json` with `measured: false` and exits.

## Metrics

- task success rate: keyword match against the final answer
- tool-call accuracy: every expected tool appears in the trace
- average latency: wall clock per task
- estimated token cost: tiktoken counts times published list prices

Live model scores stay unmeasured until someone runs the harness with a key.
Do not copy mock numbers into a live-results table.
