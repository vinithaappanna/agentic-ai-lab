"""Tool definitions and a registry with argument validation."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Callable, Mapping


_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and (not isinstance(v, float) or math.isfinite(v)),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
}


def type_errors(parameters: Mapping[str, str], arguments: dict) -> list[str]:
    """Declared parameter types that the given arguments violate. Known type
    names are string, number (int or finite float, never bool), integer and
    boolean; any other declared name is not checked. Sorted by parameter."""
    bad = []
    for key in sorted(parameters):
        check = _TYPE_CHECKS.get(parameters[key])
        if check and key in arguments and not check(arguments[key]):
            bad.append(f"{key} must be {parameters[key]}, got {type(arguments[key]).__name__}")
    return bad


@dataclass
class Tool:
    name: str
    description: str
    parameters: Mapping[str, str]  # {param_name: "type-name"}; all listed params are required
    func: Callable
    sensitive: bool = False  # True = side-effecting action a human should approve
    max_calls: int | None = None  # per-run budget; None = unlimited


@dataclass
class ToolRegistry:
    _tools: dict = field(default_factory=dict)
    _counts: dict = field(default_factory=dict)

    def register(self, description: str, parameters: dict | None = None,
                 name: str | None = None, sensitive: bool = False,
                 max_calls: int | None = None):
        """Decorator: @registry.register("what it does", {"x": "number"})

        Mark a tool sensitive=True when calling it has consequences a person
        should sign off on (flagging a claim, issuing a refund). Sensitive
        tools only run when the Agent's approver allows the call.
        """
        if max_calls is not None and (type(max_calls) is not int or max_calls < 0):
            raise ValueError("max_calls must be a non-negative integer or None")

        if parameters is not None and not isinstance(parameters, dict):
            raise ValueError("parameters must be a dictionary or None")
        schema = dict(parameters) if parameters is not None else {}
        for key, kind in schema.items():
            if not isinstance(key, str) or not key.isidentifier():
                raise ValueError("parameter names must be valid identifiers")
            if not isinstance(kind, str) or (kind not in _TYPE_CHECKS and kind != "any"):
                raise ValueError("parameter types must be string, number, integer, boolean, or any")
        schema_view = MappingProxyType(schema)

        def wrap(func: Callable) -> Callable:
            tool_name = name or func.__name__
            if tool_name in self._tools:
                raise ValueError(f"tool {tool_name!r} is already registered")
            self._tools[tool_name] = Tool(tool_name, description, schema_view,
                                          func, sensitive=sensitive, max_calls=max_calls)
            return func
        return wrap

    def reset_counts(self) -> None:
        """Start a new run: clear per-tool call counters (see max_calls)."""
        self._counts.clear()

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def inventory(self) -> list[dict]:
        """One row per registered tool, sorted by name, for a reviewer: whether
        it needs approval, its per-run call limit (None means no limit) and its
        parameter names. It reports how tools were registered; it cannot tell
        whether a tool that is not marked sensitive should have been."""
        return [{"name": t.name, "sensitive": t.sensitive, "max_calls": t.max_calls,
                 "parameters": sorted(t.parameters)}
                for t in sorted(self._tools.values(), key=lambda t: t.name)]

    def describe(self) -> str:
        """Human-readable tool list for the system prompt."""
        lines = []
        for tool in self._tools.values():
            params = ", ".join(f"{k}: {v}" for k, v in tool.parameters.items()) or "none"
            lines.append(f"- {tool.name}({params}): {tool.description}")
        return "\n".join(lines)

    def validate(self, name: str, arguments: dict) -> str | None:
        """The error observation call() would return without running the tool,
        or None when the call can run. Spends nothing."""
        tool = self._tools.get(name)
        if tool is None:
            return f"error: unknown tool {name!r}"
        if not isinstance(arguments, dict):
            return "error: action_input must be an object"
        if any(not isinstance(key, str) for key in arguments):
            return "error: action_input argument names must be strings"
        expected = set(tool.parameters)
        got = set(arguments)
        missing = expected - got
        extra = got - expected
        if missing:
            return f"error: missing arguments {sorted(missing)}"
        if extra:
            return f"error: unexpected arguments {sorted(extra)}"
        wrong = type_errors(tool.parameters, arguments)
        if wrong:
            return f"error: bad argument types: {'; '.join(wrong)}"
        if tool.max_calls is not None and self._counts.get(name, 0) >= tool.max_calls:
            return (f"error: tool {name!r} budget of {tool.max_calls} call(s) per run "
                    "is used up; continue without it or finish")
        return None

    def call(self, name: str, arguments: dict) -> str:
        """Validate and invoke a tool, returning a string observation.

        Errors come back as text instead of raising, so the model can see and
        recover from its own mistakes. Declared parameter types are enforced for
        string, number, integer and boolean, so a model that sends "900" for a
        number gets an error instead of silently running a tool on a string.
        """
        problem = self.validate(name, arguments)
        if problem:
            return problem
        tool = self._tools[name]
        self._counts[name] = self._counts.get(name, 0) + 1
        try:
            return str(tool.func(**arguments))
        except Exception as exc:  # the model needs to see tool failures too
            return f"error: {type(exc).__name__}: {exc}"
