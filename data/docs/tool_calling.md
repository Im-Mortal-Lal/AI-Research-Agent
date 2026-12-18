# Tool errors and retries

When a tool returns an error or an empty payload, the reflect node feeds a
structured retry hint back to the model, up to max_tool_retries. The hint
includes the tool name, the error text, and a short instruction to change the
query or arguments.

The default retry budget is 2 extra attempts after the first failure. After
that budget is spent, the model is asked to answer with whatever evidence it
has, including the error.

Retries share the same `max_steps` guard as ordinary tool loops. A failing
tool cannot keep the graph running forever.
