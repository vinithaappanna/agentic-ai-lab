"""A small ReAct-style agent loop.

Each turn the model must answer with a single JSON object:

  {"thought": "...", "action": "tool_name", "action_input": {...}}
or
  {"thought": "...", "final": "the answer"}

The loop runs the tool, feeds the observation back, and stops on "final"
or when max_steps is reached.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Callable

from .tools import ToolRegistry

# An approver decides whether a sensitive tool call may run. It receives the
# tool name and the exact arguments the model proposed, and returns True to
# allow the call. In production this is where a human reviews the action;
# in tests and demos it can be a simple rule.
Approver = Callable[[str, dict], bool]

SYSTEM_PROMPT = """You are an agent that solves tasks step by step using tools.

Available tools:
{tools}

Reply with exactly one JSON object per turn, no prose around it:
- to use a tool: {{"thought": "why", "action": "tool_name", "action_input": {{"arg": "value"}}}}
- when done:      {{"thought": "why", "final": "your answer"}}
"""


@dataclass
class Step:
    thought: str
    action: str
    action_input: dict
    observation: str
    blocked: bool = False  # True when a sensitive call was stopped before running: denied, or invalid


@dataclass
class AgentResult:
    answer: str | None
    steps: list[Step] = field(default_factory=list)
    stopped_reason: str = "final"  # "final", "max_steps" or "loop_detected"


def extract_json(text: str) -> dict | None:
    """Pull the first JSON object out of a model reply, tolerating prose around it."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            parsed, _ = decoder.raw_decode(text, start)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
    return None


class Agent:
    def __init__(self, llm, tools: ToolRegistry, max_steps: int = 8,
                 approver: Approver | None = None, max_repeats: int = 3,
                 max_observation_chars: int | None = None):
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be an integer and at least 1")
        if type(max_repeats) is not int or max_repeats < 2:
            raise ValueError("max_repeats must be an integer and at least 2")
        # Stop when the model issues the identical call this many times in a
        # row: it is stuck, and more steps only burn budget (or repeat a side effect).
        self.max_repeats = max_repeats
        if max_observation_chars is not None and (type(max_observation_chars) is not int or max_observation_chars < 20):
            raise ValueError("max_observation_chars must be an integer and at least 20")
        # Cap on how much of one tool result goes back to the model (the Step keeps
        # the full text for audit). Bounds context growth when a tool returns a lot.
        self.max_observation_chars = max_observation_chars
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        # Human-in-the-loop hook for tools registered with sensitive=True.
        # Fail closed: with no approver, sensitive tools never run.
        self.approver = approver

    def _approved(self, name: str, arguments: dict) -> bool:
        """Decide whether a sensitive tool call may execute.

        Fails closed: no approver, or an approver that errors, means denied -
        a sensitive action must never run because the safety check broke.
        """
        if self.approver is None:
            return False
        if not isinstance(arguments, dict):
            return False
        try:
            return bool(self.approver(name, arguments))
        except Exception:
            return False

    def run(self, task: str) -> AgentResult:
        messages = [{"role": "user", "content": task}]
        steps: list[Step] = []
        system = SYSTEM_PROMPT.format(tools=self.tools.describe() or "(no tools)")

        self.tools.reset_counts()
        repeats = 0
        last_call = None
        for _ in range(self.max_steps):
            raw = self.llm.complete(system, messages)
            messages.append({"role": "assistant", "content": raw})
            parsed = extract_json(raw)
            if parsed is None:
                messages.append({"role": "user", "content":
                    "observation: your reply was not valid JSON; respond with one JSON object"})
                continue
            if "final" in parsed and ("action" in parsed or "action_input" in parsed):
                messages.append({"role": "user", "content":
                    "observation: choose either a final answer or a tool action, not both"})
                continue
            if "final" in parsed:
                answer = parsed["final"]
                if not isinstance(answer, str) or not answer.strip():
                    messages.append({"role": "user", "content":
                        "observation: final must be a non-empty string"})
                    continue
                return AgentResult(answer=answer, steps=steps,
                                   stopped_reason="final")
            action = parsed.get("action")
            if not isinstance(action, str) or not action.strip():
                messages.append({"role": "user", "content":
                    "observation: action must be a non-empty string naming a tool"})
                continue
            action_input = parsed.get("action_input", {})
            if not isinstance(action_input, dict):
                messages.append({"role": "user", "content":
                    "observation: action_input must be a JSON object"})
                continue
            tool = self.tools.get(action)
            blocked = False
            # Check the call can run before asking for approval: an approver must not be
            # asked about, or spend a budget on, a call the registry would reject.
            invalid = self.tools.validate(action, action_input) if tool is not None and tool.sensitive else None
            if invalid:
                blocked = True
                observation = invalid
            # The approver gets a copy, so it cannot change what then runs.
            elif tool is not None and tool.sensitive and not self._approved(action, copy.deepcopy(action_input)):
                blocked = True
                observation = (
                    f"error: tool {action!r} is sensitive and approval was denied; "
                    "do not retry the same call - continue without it or finish"
                )
            else:
                observation = self.tools.call(action, action_input)
            steps.append(Step(
                thought=str(parsed.get("thought", "")),
                action=action,
                action_input=action_input,
                observation=observation,
                blocked=blocked,
            ))
            shown = observation
            cap = self.max_observation_chars
            if cap is not None and len(observation) > cap:
                shown = observation[:cap] + f" ... [truncated {len(observation) - cap} of {len(observation)} chars]"
            messages.append({"role": "user", "content": f"observation: {shown}"})
            call = (action, json.dumps(action_input, sort_keys=True, default=str))
            repeats = repeats + 1 if call == last_call else 1
            last_call = call
            if repeats >= self.max_repeats:
                return AgentResult(answer=None, steps=steps, stopped_reason="loop_detected")

        return AgentResult(answer=None, steps=steps, stopped_reason="max_steps")
