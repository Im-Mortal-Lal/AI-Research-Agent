# Results

This directory stores measured local checks and evaluation output.

- `local_verification.json` records pytest and tool checks that ran on this
  machine without a paid LLM key. `measured: true`.
- `eval_dry_run.json` records dataset schema validation.
- `mock_eval.json` records the 50-task mock-LLM self-check. Those figures are
  not live model scores.
- `live_eval.json` is reserved for gpt-4o-mini / Gemini runs. Until someone
  runs `python -m research_agent.eval` with a provider key, it stays
  `measured: false` with the reason `not yet measured; requires OPENAI_API_KEY`.
