"""Isolated child process that executes a Python snippet with tight limits."""

from __future__ import annotations

import builtins
import io
import json
import sys
import traceback
from typing import Any

BLOCKED_MODULES = {
    "socket",
    "ssl",
    "http",
    "http.client",
    "urllib",
    "urllib.request",
    "urllib3",
    "requests",
    "aiohttp",
    "httpx",
    "ftplib",
    "smtplib",
    "subprocess",
    "multiprocessing",
    "ctypes",
    "os",
    "sys",
    "pathlib",
    "shutil",
    "importlib",
    "pty",
    "signal",
    "pickle",
    "shelve",
    "sqlite3",
    "webbrowser",
    "asyncio",
}

ALLOWED_MODULES = {
    "math",
    "statistics",
    "json",
    "re",
    "datetime",
    "collections",
    "itertools",
    "functools",
    "decimal",
    "fractions",
    "random",
    "string",
    "typing",
    "operator",
    "heapq",
    "bisect",
    "copy",
    "enum",
    "dataclasses",
    "textwrap",
    "hashlib",
    "base64",
    "pprint",
    "numbers",
    "cmath",
    "array",
}


class RestrictedImporter:
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
        root = fullname.split(".", 1)[0]
        if fullname in BLOCKED_MODULES or root in BLOCKED_MODULES:
            raise ImportError(f"import of {fullname!r} is blocked in the sandbox")
        if root not in ALLOWED_MODULES and fullname not in ALLOWED_MODULES:
            raise ImportError(f"import of {fullname!r} is not allowed in the sandbox")
        return None


_REAL_IMPORT = builtins.__import__


def _safe_import(
    name: str,
    globals: Any = None,
    locals: Any = None,
    fromlist: Any = (),
    level: int = 0,
) -> Any:
    if level:
        raise ImportError("relative imports are blocked in the sandbox")
    root = name.split(".", 1)[0]
    if name in BLOCKED_MODULES or root in BLOCKED_MODULES:
        raise ImportError(f"import of {name!r} is blocked in the sandbox")
    if root not in ALLOWED_MODULES and name not in ALLOWED_MODULES:
        raise ImportError(f"import of {name!r} is not allowed in the sandbox")
    return _REAL_IMPORT(name, globals, locals, fromlist, level)


def _safe_builtins() -> dict[str, Any]:
    allowed = {
        "abs": abs,
        "all": all,
        "any": any,
        "ascii": ascii,
        "bin": bin,
        "bool": bool,
        "bytearray": bytearray,
        "bytes": bytes,
        "callable": callable,
        "chr": chr,
        "complex": complex,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "format": format,
        "frozenset": frozenset,
        "getattr": getattr,
        "hasattr": hasattr,
        "hash": hash,
        "hex": hex,
        "int": int,
        "isinstance": isinstance,
        "issubclass": issubclass,
        "iter": iter,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "next": next,
        "object": object,
        "oct": oct,
        "ord": ord,
        "pow": pow,
        "print": print,
        "range": range,
        "repr": repr,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "type": type,
        "zip": zip,
        "True": True,
        "False": False,
        "None": None,
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "IndexError": IndexError,
        "RuntimeError": RuntimeError,
        "StopIteration": StopIteration,
        "ZeroDivisionError": ZeroDivisionError,
        "AssertionError": AssertionError,
        "__import__": _safe_import,
    }
    return allowed


def _apply_limits(timeout: float) -> None:
    try:
        import resource
    except ImportError:
        return
    cpu = max(1, int(timeout) + 1)
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    except (ValueError, OSError):
        pass
    try:
        memory = 256 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
    except (ValueError, OSError, AttributeError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    except (ValueError, OSError):
        pass


def run_snippet(code: str, max_output: int, timeout: float) -> dict[str, Any]:
    _apply_limits(timeout)
    sys.meta_path.insert(0, RestrictedImporter())
    stdout = io.StringIO()
    stderr = io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = stdout, stderr
    result: Any = None
    error = None
    try:
        compiled = compile(code, "<sandbox>", "exec")
        globals_dict: dict[str, Any] = {
            "__builtins__": _safe_builtins(),
            "__name__": "__sandbox__",
        }
        exec(compiled, globals_dict, globals_dict)  # noqa: S102
        if "result" in globals_dict:
            result = globals_dict["result"]
    except Exception:
        error = traceback.format_exc(limit=8)
    finally:
        sys.stdout, sys.stderr = old_out, old_err

    out_text = stdout.getvalue()
    err_text = stderr.getvalue()
    truncated = False
    if len(out_text) > max_output:
        out_text = out_text[:max_output]
        truncated = True
    if len(err_text) > max_output:
        err_text = err_text[:max_output]
        truncated = True

    payload = {
        "ok": error is None,
        "stdout": out_text,
        "stderr": err_text,
        "result": _jsonable(result),
        "truncated": truncated,
        "empty": not out_text and result is None and error is None,
        "error": error,
    }
    return payload


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)


def main() -> None:
    raw = sys.stdin.read()
    request = json.loads(raw)
    payload = run_snippet(
        code=request["code"],
        max_output=int(request.get("max_output", 8000)),
        timeout=float(request.get("timeout", 5)),
    )
    sys.stdout.write(json.dumps(payload))


if __name__ == "__main__":
    main()
