# Evaluation harness

The evaluation set contains 50 tasks across five categories with 10 tasks each.
The categories are `web_search`, `sql_query`, `python_exec`, `doc_search`, and
`multi_tool`. Each task lists the expected tool names and a reference answer.

The runner records task success, tool-call accuracy, average latency, and an
estimated token cost. Live model scores are only written after a real run with
an API key. Offline checks use the mock LLM and are labeled as mock results.

A task counts as a tool-call hit when every expected tool appears at least once
in the trace. Answer success uses keyword checks against the reference answer,
not a second LLM judge.
