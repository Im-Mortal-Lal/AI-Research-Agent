# Results

This directory stores measured local checks and evaluation output.

- `local_verification.json` records pytest and tool checks that ran without a
  paid LLM key. `measured: true`.
- `eval_dry_run.json` records dataset schema validation.
- `mock_eval.json` records the 50-task mock-LLM self-check. Those figures are
  not live model scores.
- `live_eval.json` is the measured 50-task local Ollama run
  (`llama3.2:latest`). It records 76.0% task success, 84.0% tool-call
  accuracy, 16.2763 s average latency, and $0.00 estimated cost. Web search
  used DuckDuckGo because no Tavily key was set. gpt-4o-mini and Gemini are
  still unmeasured.
