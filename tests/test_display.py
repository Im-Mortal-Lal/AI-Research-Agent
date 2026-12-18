from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DISPLAY = ROOT / "src" / "research_agent" / "static" / "display.js"


def run_display(expression: str):
    script = (
        "const d = require(" + json.dumps(str(DISPLAY)) + ");\n"
        "const value = " + expression + ";\n"
        "process.stdout.write(JSON.stringify(value));\n"
    )
    completed = subprocess.run(
        ["node", "-e", script],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def test_sql_result_is_a_value_not_json():
    payload = json.dumps(
        {"ok": True, "empty": False, "columns": ["n"], "rows": [[3503]], "row_count": 1}
    )
    text = run_display(f"d.summarizeResult('sql_query', {json.dumps(payload)})")
    assert "3503" in text
    assert "{" not in text
    assert "ok" not in text


def test_python_result_shows_stdout_only():
    payload = json.dumps(
        {"ok": True, "stdout": "3628800\n", "stderr": "", "result": 3628800, "error": None}
    )
    text = run_display(f"d.summarizeResult('python_exec', {json.dumps(payload)})")
    assert text == "3628800"


def test_hitl_args_show_code_without_tool_call_envelope():
    args = {"code": "import math\nprint(math.factorial(10))"}
    text = run_display(f"d.summarizeArgs('python_exec', {json.dumps(args)})")
    assert "factorial" in text
    assert "tool_call" not in text
    assert "{" not in text


def test_assistant_tool_dump_is_hidden():
    raw = (
        'Tool results:\n'
        'sql_query: {"ok": true, "empty": false, "columns": ["n"], "rows": [[3503]]}'
    )
    text = run_display(f"d.displayAssistant({json.dumps(raw)})")
    assert "3503" in text
    assert "{" not in text
    assert "Tool results" not in text


def test_assistant_keeps_prose_and_drops_json_blob():
    raw = 'There are 3503 tracks.\n{"ok": true, "rows": [[3503]], "empty": false}'
    text = run_display(f"d.displayAssistant({json.dumps(raw)})")
    assert text == "There are 3503 tracks."


def test_unstructured_json_object_is_not_shown_raw():
    raw = '{"foo": 1, "nested": {"bar": 2}}'
    text = run_display(f"d.displayAssistant({json.dumps(raw)})")
    assert "{" not in text
    assert "foo" not in text


def test_model_json_answer_field_is_unwrapped():
    raw = json.dumps({"response": "Iron Maiden has 213 tracks."})
    text = run_display(f"d.displayAssistant({json.dumps(raw)})")
    assert text == "Iron Maiden has 213 tracks."
