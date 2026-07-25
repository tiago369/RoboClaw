"""Tests for AgentLoop's task-failure recovery layer — the external
monitoring loop described in main.md S3.6.2/S4.4.2: on a reported task
failure, give the agent exactly one more full attempt with failure context
before the user ever sees the failed attempt."""
from __future__ import annotations

import pytest

from roboclaw.agent.loop import AgentLoop


def _mk_loop() -> AgentLoop:
    loop = AgentLoop.__new__(AgentLoop)
    loop._TASK_FAILED_MARKER = AgentLoop._TASK_FAILED_MARKER
    return loop


class _RecordingRunner:
    """Stand-in for AgentLoop._run_agent_loop that records calls and returns
    a scripted sequence of (content, tools_used, messages) results."""

    def __init__(self, *results):
        self._results = list(results)
        self.calls: list[list[dict]] = []

    async def __call__(self, messages, on_progress=None):
        self.calls.append(messages)
        content = self._results.pop(0)
        return content, [], messages


@pytest.mark.asyncio
async def test_no_retry_when_no_failure_marker():
    loop = _mk_loop()
    runner = _RecordingRunner()
    loop._run_agent_loop = runner

    result = await loop._maybe_retry_failed_task([], "All done, task succeeded.", None)

    assert result == "All done, task succeeded."
    assert runner.calls == []  # never retried


@pytest.mark.asyncio
async def test_none_content_is_noop():
    loop = _mk_loop()
    runner = _RecordingRunner()
    loop._run_agent_loop = runner

    result = await loop._maybe_retry_failed_task([], None, None)

    assert result is None
    assert runner.calls == []


@pytest.mark.asyncio
async def test_retries_once_on_reported_failure():
    loop = _mk_loop()
    runner = _RecordingRunner("Second attempt succeeded.")
    loop._run_agent_loop = runner

    initial = [{"role": "system", "content": "sys"}, {"role": "user", "content": "pick up the cube"}]
    failure = f"Couldn't grasp the cube, it slipped.\n{AgentLoop._TASK_FAILED_MARKER}"

    result = await loop._maybe_retry_failed_task(initial, failure, None)

    assert result == "Second attempt succeeded."
    assert len(runner.calls) == 1
    retry_messages = runner.calls[0]
    # original conversation preserved, plus one injected failure-context message
    assert retry_messages[:2] == initial
    assert retry_messages[-1]["role"] == "user"
    assert "previous attempt" in retry_messages[-1]["content"].lower()
    assert "slipped" in retry_messages[-1]["content"]


@pytest.mark.asyncio
async def test_second_failure_is_reported_without_a_third_attempt():
    loop = _mk_loop()
    second_failure = f"Retried and it slipped again.\n{AgentLoop._TASK_FAILED_MARKER}"
    runner = _RecordingRunner(second_failure)
    loop._run_agent_loop = runner

    first_failure = f"Couldn't grasp the cube.\n{AgentLoop._TASK_FAILED_MARKER}"
    result = await loop._maybe_retry_failed_task([{"role": "user", "content": "go"}], first_failure, None)

    assert result == "Retried and it slipped again."  # marker stripped, no further retry
    assert len(runner.calls) == 1  # exactly one retry attempt, never a second


def test_strip_failure_marker():
    assert AgentLoop._strip_failure_marker(None) is None
    assert AgentLoop._strip_failure_marker("") == ""
    assert AgentLoop._strip_failure_marker("ok") == "ok"
    assert AgentLoop._strip_failure_marker(
        f"done\n{AgentLoop._TASK_FAILED_MARKER}"
    ) == "done"
