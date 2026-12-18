"""Sandboxed Python executor tool."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from langchain_core.tools import tool

from research_agent.config import get_settings

RUNNER = Path(__file__).with_name("sandbox_runner.py")


def execute_python(code: str, timeout: float | None = None, max_output: int | None = None) -> dict:
    settings = get_settings()
    timeout = settings.python_exec_timeout if timeout is None else timeout
    max_output = settings.python_exec_max_output if max_output is None else max_output
    request = json.dumps({"code": code, "timeout": timeout, "max_output": max_output})
    env = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": "0",
    }
    try:
        completed = subprocess.run(
            [sys.executable, "-I", str(RUNNER)],
            input=request,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            cwd=str(RUNNER.parent),
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "empty": False,
            "error": f"python_exec timed out after {timeout} seconds",
            "stdout": "",
            "stderr": "",
            "truncated": False,
        }

    if completed.returncode != 0 and not completed.stdout.strip():
        err = (completed.stderr or "sandbox process failed").strip()
        return {
            "ok": False,
            "empty": False,
            "error": err[:max_output],
            "stdout": "",
            "stderr": err[:max_output],
            "truncated": False,
        }

    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {
            "ok": False,
            "empty": not completed.stdout.strip(),
            "error": "sandbox returned non-JSON output",
            "stdout": completed.stdout[:max_output],
            "stderr": (completed.stderr or "")[:max_output],
            "truncated": len(completed.stdout) > max_output,
        }
    return payload


@tool("python_exec")
def python_exec(code: str) -> str:
    """Run Python code in an isolated subprocess.

    Sensitive tool: requires human approval unless HITL is disabled.
    The sandbox has a strict timeout, an output size cap, restricted builtins
    and imports, a stripped environment, and no network access.
    Assign a value to `result` or print output. Returns JSON.
    """
    return json.dumps(execute_python(code), ensure_ascii=False)
