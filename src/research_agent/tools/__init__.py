"""Structured tools exposed to the research agent."""

from research_agent.tools.doc_search import doc_search
from research_agent.tools.python_exec import python_exec
from research_agent.tools.sql_query import sql_query
from research_agent.tools.web_search import web_search

ALL_TOOLS = [web_search, python_exec, sql_query, doc_search]
SAFE_TOOLS = [web_search, sql_query, doc_search]
SENSITIVE_TOOLS = [python_exec]
TOOL_BY_NAME = {tool.name: tool for tool in ALL_TOOLS}

__all__ = [
    "ALL_TOOLS",
    "SAFE_TOOLS",
    "SENSITIVE_TOOLS",
    "TOOL_BY_NAME",
    "doc_search",
    "python_exec",
    "sql_query",
    "web_search",
]
