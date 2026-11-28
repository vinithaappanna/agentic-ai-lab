import pytest

from agentlab import Agent, MockLLM, ToolRegistry
from agentlab.llm import RetryingLLM


class Flaky:
    def __init__(self, fail_times, exc=RuntimeError):
        self.fail_times, self.exc, self.n = fail_times, exc, 0

    def complete(self, system, messages):
        self.n += 1
        if self.n <= self.fail_times:
            raise self.exc("boom")
        return '{"thought": "ok", "final": "done"}'


def test_retries_then_succeeds_with_backoff_schedule():
    sleeps = []
    llm = RetryingLLM(Flaky(2), attempts=3, backoff_s=0.5, sleep=sleeps.append)
    assert "done" in llm.complete("s", [])
    assert llm.calls == 3 and llm.failures == 2 and sleeps == [0.5, 1.0]


def test_final_failure_raises_original_and_counts():
    llm = RetryingLLM(Flaky(5), attempts=2, sleep=lambda s: None)
    with pytest.raises(RuntimeError, match="boom"):
        llm.complete("s", [])
    assert llm.calls == 2 and llm.failures == 2


def test_only_listed_exceptions_are_retried_and_bad_attempts_rejected():
    llm = RetryingLLM(Flaky(1, exc=KeyError), attempts=3, retry_on=(TimeoutError,))
    with pytest.raises(KeyError):
        llm.complete("s", [])
    assert llm.calls == 1
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            RetryingLLM(MockLLM([]), attempts=bad)


def test_agent_run_survives_one_transient_error():
    agent = Agent(RetryingLLM(Flaky(1), sleep=lambda s: None), ToolRegistry())
    assert agent.run("x").answer == "done"
