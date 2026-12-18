"""50-task evaluation runner."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research_agent.config import PROJECT_ROOT, get_settings, reset_settings_cache
from research_agent.graph import build_checkpointer, build_graph
from research_agent.llm import CURRENT_TASK, MockChatModel, estimate_tokens
from research_agent.runtime import collect_tool_names, invoke_turn, new_thread_id, resume_turn

TASKS_PATH = PROJECT_ROOT / "eval" / "tasks.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results"
CATEGORIES = ("web_search", "sql_query", "python_exec", "doc_search", "multi_tool")


def load_tasks(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or TASKS_PATH
    tasks = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                tasks.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_no}: {exc}") from exc
    return tasks


def validate_tasks(tasks: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    if len(tasks) != 50:
        errors.append(f"expected 50 tasks, found {len(tasks)}")
    counts = {category: 0 for category in CATEGORIES}
    seen_ids: set[str] = set()
    required = {"id", "category", "question", "expected_tools", "reference_answer"}
    for task in tasks:
        missing = required - set(task)
        if missing:
            errors.append(f"{task.get('id', '?')} missing fields: {sorted(missing)}")
            continue
        if task["id"] in seen_ids:
            errors.append(f"duplicate id {task['id']}")
        seen_ids.add(task["id"])
        category = task["category"]
        if category not in counts:
            errors.append(f"{task['id']} has unknown category {category}")
        else:
            counts[category] += 1
        if not isinstance(task["expected_tools"], list) or not task["expected_tools"]:
            errors.append(f"{task['id']} expected_tools must be a non-empty list")
        if not str(task["reference_answer"]).strip():
            errors.append(f"{task['id']} has an empty reference_answer")
    for category, count in counts.items():
        if count != 10:
            errors.append(f"category {category} has {count} tasks, expected 10")
    return errors


def answer_matches(answer: str, task: dict[str, Any]) -> bool:
    text = (answer or "").lower()
    keywords = task.get("answer_keywords") or []
    if keywords:
        return all(str(keyword).lower() in text for keyword in keywords)
    reference = str(task.get("reference_answer") or "").lower()
    return bool(reference) and reference in text


def tools_match(called: list[str], expected: list[str]) -> bool:
    called_set = set(called)
    return all(name in called_set for name in expected)


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int, model: str) -> float:
    # Public list prices used only as an estimate, not a measured bill.
    prices = {
        "gpt-4o-mini": (0.15 / 1_000_000, 0.60 / 1_000_000),
        "gemini-2.0-flash": (0.10 / 1_000_000, 0.40 / 1_000_000),
    }
    in_price, out_price = prices.get(model, (0.0, 0.0))
    return prompt_tokens * in_price + completion_tokens * out_price


def run_task(graph, task: dict[str, Any], auto_approve: bool) -> dict[str, Any]:
    token = CURRENT_TASK.set(task)
    thread_id = new_thread_id()
    started = time.perf_counter()
    try:
        status = invoke_turn(graph, task["question"], thread_id)
        if status["interrupted"] and auto_approve:
            status = resume_turn(graph, thread_id, approved=True)
        latency = time.perf_counter() - started
        called = collect_tool_names(graph, thread_id)
        answer = status.get("final_answer") or ""
        prompt_tokens = estimate_tokens(task["question"])
        completion_tokens = estimate_tokens(answer)
        return {
            "id": task["id"],
            "category": task["category"],
            "latency_s": round(latency, 4),
            "tools_called": called,
            "tool_call_hit": tools_match(called, task["expected_tools"]),
            "success": answer_matches(answer, task),
            "answer": answer,
            "interrupted": status.get("interrupted", False),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
    finally:
        CURRENT_TASK.reset(token)


def summarize(rows: list[dict[str, Any]], model: str) -> dict[str, Any]:
    n = len(rows) or 1
    success = sum(1 for row in rows if row["success"]) / n
    tool_acc = sum(1 for row in rows if row["tool_call_hit"]) / n
    avg_latency = sum(row["latency_s"] for row in rows) / n
    prompt_tokens = sum(row["prompt_tokens"] for row in rows)
    completion_tokens = sum(row["completion_tokens"] for row in rows)
    cost = estimate_cost_usd(prompt_tokens, completion_tokens, model)
    by_category: dict[str, Any] = {}
    for category in CATEGORIES:
        subset = [row for row in rows if row["category"] == category]
        if not subset:
            continue
        by_category[category] = {
            "n": len(subset),
            "task_success_rate": sum(1 for row in subset if row["success"]) / len(subset),
            "tool_call_accuracy": sum(1 for row in subset if row["tool_call_hit"]) / len(subset),
        }
    return {
        "n_tasks": len(rows),
        "task_success_rate": round(success, 4),
        "tool_call_accuracy": round(tool_acc, 4),
        "average_latency_s": round(avg_latency, 4),
        "estimated_token_cost_usd": round(cost, 6),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "by_category": by_category,
    }


def write_unmeasured_live_results() -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "measured": False,
        "reason": "not yet measured; requires OPENAI_API_KEY",
        "models": {
            "gpt-4o-mini": {
                "measured": False,
                "reason": "not yet measured; requires OPENAI_API_KEY",
                "task_success_rate": None,
                "tool_call_accuracy": None,
                "average_latency_s": None,
                "estimated_token_cost_usd": None,
            },
            "gemini": {
                "measured": False,
                "reason": "not yet measured; requires GEMINI_API_KEY",
                "task_success_rate": None,
                "tool_call_accuracy": None,
                "average_latency_s": None,
                "estimated_token_cost_usd": None,
            },
        },
        "written_at": datetime.now(timezone.utc).isoformat(),
    }
    path = RESULTS_DIR / "live_eval.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def run_eval(
    *,
    mock: bool = False,
    dry_run: bool = False,
    limit: int | None = None,
    output: Path | None = None,
) -> dict[str, Any]:
    tasks = load_tasks()
    errors = validate_tasks(tasks)
    if errors:
        raise SystemExit("eval dataset invalid:\n- " + "\n- ".join(errors))

    if dry_run:
        payload = {
            "measured": True,
            "mode": "dry_run",
            "schema_ok": True,
            "n_tasks": len(tasks),
            "categories": {category: 10 for category in CATEGORIES},
            "written_at": datetime.now(timezone.utc).isoformat(),
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = output or (RESULTS_DIR / "eval_dry_run.json")
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload

    if mock:
        os.environ["LLM_PROVIDER"] = "mock"
        os.environ["HITL_ENABLED"] = "false"
        reset_settings_cache()
        llm = MockChatModel()
        settings = get_settings()
        graph = build_graph(
            llm=llm,
            settings=settings,
            checkpointer=build_checkpointer(settings, memory=True),
            hitl_enabled=False,
        )
        model_name = "mock"
        measured_live = False
    else:
        settings = get_settings()
        if settings.llm_provider == "openai" and not settings.openai_api_key:
            write_unmeasured_live_results()
            raise SystemExit(
                "Live eval requires OPENAI_API_KEY. Wrote results/live_eval.json with measured: false."
            )
        graph = build_graph(
            settings=settings,
            checkpointer=build_checkpointer(settings, memory=True),
            hitl_enabled=False,
        )
        model_name = settings.openai_model if settings.llm_provider == "openai" else settings.llm_provider
        measured_live = True

    selected = tasks[:limit] if limit else tasks
    rows = [run_task(graph, task, auto_approve=True) for task in selected]
    summary = summarize(rows, model_name if model_name != "mock" else "gpt-4o-mini")
    if mock:
        summary["estimated_token_cost_usd"] = 0.0
    payload = {
        "measured": True if mock else measured_live,
        "mode": "mock" if mock else "live",
        "model": model_name,
        "note": (
            "Mock LLM self-check. These figures are not live gpt-4o-mini or Gemini scores."
            if mock
            else "Live model evaluation."
        ),
        "summary": summary,
        "tasks": rows,
        "written_at": datetime.now(timezone.utc).isoformat(),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = output or (RESULTS_DIR / ("mock_eval.json" if mock else "live_eval.json"))
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the 50-task research-agent eval.")
    parser.add_argument("--mock", action="store_true", help="Use the deterministic mock LLM")
    parser.add_argument("--dry-run", action="store_true", help="Validate the dataset only")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    payload = run_eval(mock=args.mock, dry_run=args.dry_run, limit=args.limit, output=args.output)
    print(json.dumps({k: payload[k] for k in payload if k != "tasks"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
