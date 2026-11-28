"""LLM interface used by the agent loop.

Any object with `complete(system: str, messages: list[dict]) -> str` works,
so swapping the mock for a real model (OpenAI, Anthropic, a local model)
means writing one thin adapter, not touching the agent.
"""
from __future__ import annotations

from typing import Callable, Protocol, Sequence, Union

Message = dict
Response = Union[str, Callable[[Sequence[Message]], str]]


class LLM(Protocol):
    def complete(self, system: str, messages: list[Message]) -> str: ...


class MockLLM:
    """A scripted LLM for tests and examples.

    Responses are returned in order. A response can be a string or a callable
    that receives the message list and returns a string. When the script runs
    out, the mock replies with a final answer so loops still terminate.
    """

    def __init__(self, responses: Sequence[Response]):
        self._responses = list(responses)
        self.calls: list[list[Message]] = []

    def complete(self, system: str, messages: list[Message]) -> str:
        self.calls.append(list(messages))
        if not self._responses:
            return '{"thought": "script exhausted", "final": "no scripted answer"}'
        response = self._responses.pop(0)
        return response(messages) if callable(response) else response


class RetryingLLM:
    """Wrap any LLM and retry `complete` when it raises, up to `attempts`
    total calls. After the last failure the original exception is raised, so
    the agent fails loudly rather than continuing on a made-up answer. Only the
    exception types in `retry_on` are retried (default: any Exception); others
    propagate immediately. `sleep` is injectable so tests do not wait. Counts:
    `.failures` (retried or final errors) and `.calls` (total attempts)."""

    def __init__(self, llm, attempts: int = 3, retry_on: tuple = (Exception,),
                 backoff_s: float = 0.0, sleep: Callable[[float], None] | None = None):
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
            raise ValueError("attempts must be a positive integer")
        import time
        self._llm = llm
        self.attempts = attempts
        self.retry_on = retry_on
        self.backoff_s = backoff_s
        self._sleep = sleep or time.sleep
        self.failures = 0
        self.calls = 0

    def complete(self, system: str, messages: list[Message]) -> str:
        for attempt in range(1, self.attempts + 1):
            self.calls += 1
            try:
                return self._llm.complete(system, messages)
            except self.retry_on:
                self.failures += 1
                if attempt == self.attempts:
                    raise
                if self.backoff_s:
                    self._sleep(self.backoff_s * attempt)
