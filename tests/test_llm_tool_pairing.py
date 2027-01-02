"""Tests for the request-layer tool_call / ToolMessage pairing repair."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from octop_harness.llm.factory import _repair_tool_pairing


def _ai(*ids: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": i} for i in ids])


def test_leading_orphan_tool_is_dropped() -> None:
    messages = [ToolMessage(content="x", tool_call_id="c1"), AIMessage(content="ok")]
    result = _repair_tool_pairing(messages)
    assert result == [messages[1]]


def test_missing_result_gets_placeholder_right_after_ai() -> None:
    ai = _ai("c1", "c2")
    messages = [ai, ToolMessage(content="r1", tool_call_id="c1"), HumanMessage(content="next")]
    result = _repair_tool_pairing(messages)
    assert [type(m).__name__ for m in result] == ["AIMessage", "ToolMessage", "ToolMessage", "HumanMessage"]
    assert result[2].tool_call_id == "c2"


def test_trailing_ai_tool_calls_not_patched() -> None:
    messages = [HumanMessage(content="q"), _ai("c1")]
    assert _repair_tool_pairing(messages) is messages


def test_valid_sequence_returned_unchanged() -> None:
    messages = [
        HumanMessage(content="q"),
        _ai("c1"),
        ToolMessage(content="r", tool_call_id="c1"),
        AIMessage(content="done"),
    ]
    assert _repair_tool_pairing(messages) is messages


def test_non_list_input_passthrough() -> None:
    assert _repair_tool_pairing("hello") == "hello"
