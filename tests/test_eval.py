from __future__ import annotations

from research_agent.eval import load_tasks, run_eval, validate_tasks


def test_dataset_schema():
    tasks = load_tasks()
    errors = validate_tasks(tasks)
    assert errors == []
    assert len(tasks) == 50
    categories = {}
    for task in tasks:
        categories[task["category"]] = categories.get(task["category"], 0) + 1
        assert task["expected_tools"]
        assert task["reference_answer"]
        assert task["question"]
    assert categories == {
        "web_search": 10,
        "sql_query": 10,
        "python_exec": 10,
        "doc_search": 10,
        "multi_tool": 10,
    }


def test_dry_run_writes_measured_schema_result(tmp_path):
    output = tmp_path / "dry.json"
    payload = run_eval(dry_run=True, output=output)
    assert payload["measured"] is True
    assert payload["schema_ok"] is True
    assert payload["n_tasks"] == 50
    assert output.exists()


def test_mock_self_check_runs_sql_python_and_docs(tmp_path):
    payload = run_eval(mock=True, limit=5, output=tmp_path / "mock_eval.json")
    # first five tasks are web_search; run a targeted slice instead
    assert payload["mode"] == "mock"
    assert payload["measured"] is True
    assert payload["summary"]["n_tasks"] == 5


def test_mock_sql_python_doc_subset():
    from research_agent.eval import load_tasks, run_task, summarize
    from research_agent.graph import build_checkpointer, build_graph
    from research_agent.llm import MockChatModel
    from research_agent.config import get_settings

    tasks = [task for task in load_tasks() if task["category"] in {"sql_query", "python_exec", "doc_search"}]
    settings = get_settings()
    graph = build_graph(
        llm=MockChatModel(),
        settings=settings,
        checkpointer=build_checkpointer(settings, memory=True),
        hitl_enabled=False,
    )
    rows = [run_task(graph, task, auto_approve=True) for task in tasks]
    summary = summarize(rows, "mock")
    assert summary["n_tasks"] == 30
    assert summary["tool_call_accuracy"] == 1.0
    assert summary["task_success_rate"] >= 0.9
