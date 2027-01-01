"""Tests for turn-scoped QuickJS PTC conversation mode."""

from __future__ import annotations

import json
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain.agents.middleware import ModelRequest
from langchain.tools import ToolRuntime
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.config import var_child_runnable_config
from langgraph.prebuilt.tool_node import ToolCallRequest

from octop_harness.config import HarnessAgentConfig
from octop_harness.middleware.ptc_mode import (
    DEFAULT_PTC_EXCLUDED_TOOLS,
    PTCConfig,
    build_ptc_middleware,
    compute_ptc_allowlist,
    is_quickjs_available,
)


@contextmanager
def _configurable(**kwargs: object):
    token = var_child_runnable_config.set({"configurable": kwargs})
    try:
        yield
    finally:
        var_child_runnable_config.reset(token)


def _tool(name: str) -> StructuredTool:
    return StructuredTool.from_function(
        func=lambda: "ok",
        name=name,
        description=name,
    )


def test_ptc_config_defaults_and_round_trip(tmp_path) -> None:
    cfg = PTCConfig()
    assert cfg.enabled is True
    assert cfg.mode == "turn"
    assert cfg.tool_name == "eval"
    assert cfg.ptc_tools == ()
    assert cfg.subagents is False
    assert {"execute", "task", "ask_user_question", "tool_search"} <= DEFAULT_PTC_EXCLUDED_TOOLS

    data = cfg.to_dict()
    rebuilt = PTCConfig.from_dict(data)
    assert rebuilt == cfg

    agent_cfg = HarnessAgentConfig(workspace_dir=tmp_path, ptc=PTCConfig(ptc_tools=("lookup_order",), max_ptc_calls=8))
    agent_rebuilt = HarnessAgentConfig.from_dict(agent_cfg.to_dict())
    assert agent_rebuilt.ptc is not None
    assert agent_rebuilt.ptc.ptc_tools == ("lookup_order",)
    assert agent_rebuilt.ptc.max_ptc_calls == 8


def test_ptc_config_validation_errors() -> None:
    with pytest.raises(ValueError, match="ptc mode"):
        PTCConfig(mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tool_name"):
        PTCConfig(tool_name="   ")
    with pytest.raises(ValueError, match="max_ptc_calls"):
        PTCConfig(max_ptc_calls=0)
    with pytest.raises(ValueError, match="timeout"):
        PTCConfig(timeout=0)
    with pytest.raises(ValueError, match="memory_limit"):
        PTCConfig(memory_limit=0)
    with pytest.raises(ValueError, match="max_result_chars"):
        PTCConfig(max_result_chars=0)
    with pytest.raises(ValueError, match="max_snapshot_bytes"):
        PTCConfig(max_snapshot_bytes=0)


def test_compute_ptc_allowlist_excludes_risky_and_narrows() -> None:
    tools = [
        _tool("eval"),
        _tool("task"),
        _tool("execute"),
        _tool("ask_user_question"),
        _tool("tool_search"),
        _tool("read_file"),
        _tool("lookup_order"),
        _tool("dangerous_write"),
    ]
    allow = compute_ptc_allowlist(tools, config=PTCConfig(), blocked_tools=["dangerous_write"])
    assert allow == ["lookup_order", "read_file"]

    narrowed = compute_ptc_allowlist(
        tools,
        config=PTCConfig(ptc_tools=("lookup_order", "execute", "dangerous_write")),
        blocked_tools=["dangerous_write"],
    )
    assert narrowed == ["lookup_order"]


def test_build_ptc_middleware_disabled_returns_none() -> None:
    assert build_ptc_middleware(config=PTCConfig(enabled=False)) is None


def test_build_ptc_middleware_unavailable_fallback_and_explicit_error() -> None:
    with patch("octop_harness.middleware.ptc_mode.is_quickjs_available", return_value=False):
        with pytest.raises(ImportError, match="octop-harness\\[quickjs\\]"):
            build_ptc_middleware(config=PTCConfig(enabled=True))

        fallback = build_ptc_middleware(config=None)
        assert fallback is not None

        req = ModelRequest(model=MagicMock(), messages=[], tools=[_tool("read_file")])
        captured: list[ModelRequest] = []

        def handler(r: ModelRequest):
            captured.append(r)
            return MagicMock()

        with _configurable(conversation_mode="craft"):
            fallback.wrap_model_call(req, handler)
        assert captured[-1].messages == []

        with _configurable(conversation_mode="ptc"):
            fallback.wrap_model_call(req, handler)
        assert len(captured[-1].messages) == 1
        assert "langchain-quickjs" in str(captured[-1].messages[0].content)


@pytest.mark.skipif(not is_quickjs_available(), reason="langchain-quickjs not installed")
@pytest.mark.asyncio
async def test_quickjs_ptc_hidden_outside_ptc_mode() -> None:
    mw = build_ptc_middleware(config=PTCConfig(mode="turn"))
    assert mw is not None
    eval_tool = mw.tools[0]
    assert eval_tool.name == "eval"

    for mode in ("craft", "ask", "plan"):
        req = ModelRequest(
            model=MagicMock(),
            messages=[],
            system_message=SystemMessage(content="base"),
            tools=[eval_tool, _tool("read_file")],
            state={"_quickjs_slot_id": "slot-test"},
        )
        captured: list[ModelRequest] = []

        async def handler(r: ModelRequest, bucket: list[ModelRequest] = captured):
            bucket.append(r)
            return MagicMock()

        with _configurable(conversation_mode=mode):
            await mw.awrap_model_call(req, handler)

        tool_names = [getattr(t, "name", None) for t in (captured[0].tools or [])]
        assert "eval" not in tool_names
        assert "read_file" in tool_names
        assert captured[0].system_message is not None
        assert captured[0].system_message.content == "base"

        call_req = ToolCallRequest(
            tool_call={"name": "eval", "args": {"code": "1 + 1"}, "id": "c1"},
            tool=eval_tool,
            state={},  # type: ignore[arg-type]
            runtime=None,  # type: ignore[arg-type]
        )
        tool_handler = AsyncMock()
        with _configurable(conversation_mode=mode):
            res = await mw.awrap_tool_call(call_req, tool_handler)
        assert isinstance(res, ToolMessage)
        assert res.status == "error"
        assert "ptc mode" in res.content
        tool_handler.assert_not_called()


@pytest.mark.skipif(not is_quickjs_available(), reason="langchain-quickjs not installed")
@pytest.mark.asyncio
async def test_quickjs_ptc_executes_batch_and_blocks_excluded_tools() -> None:
    orders = {
        "A-100": {"amount": 320, "refunds": 0},
        "A-101": {"amount": 1800, "refunds": 0},
        "A-102": {"amount": 760, "refunds": 3},
    }

    def lookup_order(order_id: str) -> dict:
        row = orders.get(order_id)
        return {"order_id": order_id, **row} if row else {"order_id": order_id, "error": "not_found"}

    lookup_tool = StructuredTool.from_function(
        func=lookup_order,
        name="lookup_order",
        description="Return one order by ID.",
    )
    execute_tool = _tool("execute")
    approved_tool = _tool("transfer_money")

    mw = build_ptc_middleware(
        config=PTCConfig(mode="call", max_ptc_calls=16),
        blocked_tools=["transfer_money"],
    )
    assert mw is not None
    eval_tool = mw.tools[0]

    slot_update = await mw.abefore_agent({}, MagicMock())
    state = dict(slot_update or {})

    req = ModelRequest(
        model=MagicMock(),
        messages=[],
        system_message=SystemMessage(content="base"),
        tools=[eval_tool, lookup_tool, execute_tool, approved_tool],
        state=state,
    )
    captured: list[ModelRequest] = []

    async def handler(r: ModelRequest):
        captured.append(r)
        return MagicMock()

    with _configurable(conversation_mode="ptc"):
        await mw.awrap_model_call(req, handler)

    prompt = str(captured[0].system_message.content if captured[0].system_message else "")
    assert "lookupOrder" in prompt
    assert "tools.execute" not in prompt
    assert "transferMoney" not in prompt
    assert "eval" in [getattr(t, "name", None) for t in (captured[0].tools or [])]

    js_code = """
    const rows = await Promise.all(["A-100", "A-101", "A-102", "A-999"].map(
      (id) => tools.lookupOrder({ order_id: id })
    ));
    const parsed = rows.map((r) => (typeof r === "string" ? JSON.parse(r) : r));
    const risky = parsed.filter((r) => !r.error && (r.amount >= 1000 || r.refunds >= 2));
    const missing = parsed.filter((r) => r.error === "not_found").map((r) => r.order_id);
    ({
      riskyIds: risky.map((r) => r.order_id),
      total: risky.reduce((s, r) => s + r.amount, 0),
      missing,
      hasExecute: typeof tools.execute,
      hasTransfer: typeof tools.transferMoney,
    });
    """
    runtime = ToolRuntime(
        state=state,
        context=None,
        config={"configurable": {"conversation_mode": "ptc", "thread_id": "t1"}},
        stream_writer=lambda _x: None,
        tool_call_id="call-eval-1",
        store=None,
    )
    result = await eval_tool.ainvoke({"code": js_code, "runtime": runtime})
    assert isinstance(result, ToolMessage)
    text = str(result.content)
    # Extract JSON/object info returned by QuickJS
    assert "A-101" in text
    assert "A-102" in text
    assert "2560" in text
    assert "A-999" in text
    assert "undefined" in text
    # Sanity check direct dict output parsing if formatted as JSON
    if text.strip().startswith("{"):
        payload = json.loads(text)
        assert payload["riskyIds"] == ["A-101", "A-102"]
        assert payload["total"] == 2560
        assert payload["missing"] == ["A-999"]
        assert payload["hasExecute"] == "undefined"
        assert payload["hasTransfer"] == "undefined"
