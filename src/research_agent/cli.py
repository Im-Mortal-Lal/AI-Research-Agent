"""Command-line entry point for a single research question."""

from __future__ import annotations

import argparse
import json
import sys

from research_agent.config import get_settings
from research_agent.graph import build_graph
from research_agent.runtime import invoke_turn, new_thread_id, resume_turn


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the research agent a question.")
    parser.add_argument("question", nargs="?", help="User question")
    parser.add_argument("--thread-id", default=None)
    parser.add_argument("--mock", action="store_true", help="Force the mock LLM")
    parser.add_argument("--no-hitl", action="store_true")
    parser.add_argument("--approve", action="store_true", help="Auto-approve sensitive tools")
    args = parser.parse_args(argv)

    if args.mock:
        import os

        os.environ["LLM_PROVIDER"] = "mock"
        from research_agent.config import reset_settings_cache

        reset_settings_cache()

    settings = get_settings()
    graph = build_graph(settings=settings, hitl_enabled=False if args.no_hitl else None)
    question = args.question or input("Question: ").strip()
    if not question:
        print("No question provided.", file=sys.stderr)
        return 2
    thread_id = args.thread_id or new_thread_id()
    status = invoke_turn(graph, question, thread_id)
    if status["interrupted"]:
        print(json.dumps({"interrupt": status["pending_tool_calls"]}, indent=2))
        if args.approve:
            status = resume_turn(graph, thread_id, approved=True)
        else:
            answer = input("Approve sensitive tool call? [y/N] ").strip().lower()
            status = resume_turn(graph, thread_id, approved=answer in {"y", "yes"})
    print(status.get("final_answer") or json.dumps(status, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
