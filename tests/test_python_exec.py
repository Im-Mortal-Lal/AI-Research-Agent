from __future__ import annotations

import json

from research_agent.tools.python_exec import execute_python, python_exec


def test_factorial():
    payload = execute_python("import math\nprint(math.factorial(6))")
    assert payload["ok"] is True
    assert "720" in payload["stdout"]


def test_timeout():
    payload = execute_python("while True:\n    pass", timeout=1)
    assert payload["ok"] is False
    assert "timed out" in payload["error"]


def test_blocks_network_and_os_imports():
    payload = execute_python("import socket\nprint(socket)")
    assert payload["ok"] is False
    assert "blocked" in (payload.get("error") or "") or "not allowed" in (payload.get("error") or "")

    payload = execute_python("import os\nprint(os.listdir('.'))")
    assert payload["ok"] is False


def test_output_cap():
    payload = execute_python("print('x' * 500)", max_output=50)
    assert payload["truncated"] is True
    assert len(payload["stdout"]) == 50


def test_tool_wrapper_json():
    raw = python_exec.invoke({"code": "result = 2 + 2\nprint(result)"})
    payload = json.loads(raw)
    assert payload["ok"] is True
    assert "4" in payload["stdout"]
