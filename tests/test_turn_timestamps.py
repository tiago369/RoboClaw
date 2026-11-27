"""Messages must carry the time they were created, not the time the turn was saved.

_save_turn only fills in a missing timestamp, and it runs once at the end of the turn, so without
creation-time stamps every message of a turn lands within microseconds of the others and the
session log carries no parse/execution timing."""
import time
from datetime import datetime

from roboclaw.agent.context import ContextBuilder
from roboclaw.agent.loop import AgentLoop
from roboclaw.providers.base import LLMProvider
from roboclaw.session.manager import Session


def _ts(msg: dict) -> float:
    return datetime.fromisoformat(msg["timestamp"]).timestamp()


def test_turn_messages_keep_creation_time_through_save(tmp_path) -> None:
    ctx = ContextBuilder(tmp_path)
    messages = ctx.build_messages(history=[], current_message="Go to the workbench.")
    time.sleep(0.05)  # LLM latency before the first tool call
    ctx.add_assistant_message(messages, None, tool_calls=[{
        "id": "c1", "type": "function",
        "function": {"name": "spot_location", "arguments": "{}"},
    }])
    time.sleep(0.05)  # tool execution
    ctx.add_tool_result(messages, "c1", "spot_location", "arrived")

    loop = AgentLoop.__new__(AgentLoop)
    loop._TOOL_RESULT_MAX_CHARS = AgentLoop._TOOL_RESULT_MAX_CHARS
    session = Session(key="test:timing")
    loop._save_turn(session, messages, skip=1)  # skip the system prompt

    user, assistant, tool = session.messages
    assert _ts(assistant) - _ts(user) >= 0.04
    assert _ts(tool) - _ts(assistant) >= 0.04


def test_timestamp_is_not_sent_to_provider() -> None:
    msgs = [
        {"role": "user", "content": "hi", "timestamp": "2026-09-26T10:00:00"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}], "timestamp": "2026-09-26T10:00:01"},
    ]
    out = LLMProvider._sanitize_empty_content(msgs)
    assert all("timestamp" not in m for m in out)
    assert out[1]["content"] is None  # the empty-content handling still applies
    assert "timestamp" in msgs[0]  # caller's list is left intact for the session log
