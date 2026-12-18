# Sandboxed Python execution

`python_exec` runs untrusted snippets in a separate process. The child process
starts with a stripped environment, a restricted import hook, and no network
modules. `socket`, `urllib`, `http`, `subprocess`, and `os` are blocked.

The sandbox default timeout is 5 seconds and stdout is capped at 8000
characters. A snippet that loops forever is killed when the timeout expires.
Oversized output is truncated and marked as truncated in the tool payload.

Because the tool can still consume CPU, it is treated as sensitive. With HITL
enabled, the graph pauses before the sandbox runs and waits for approval.
