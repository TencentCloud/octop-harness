"""Summary-input cap and failure fallback for context compaction."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from octop_harness.config import HarnessAgentConfig
from octop_harness.middleware.memory_recall import count_tokens_with_recall
from octop_harness.middleware.summarization_limits import (
    SUMMARY_FALLBACK_TEXT,
    SUMMARY_INPUT_RETRY_TOKEN_LIMIT,
    SUMMARY_INPUT_TOKEN_LIMIT,
    apply_summarization_policy,
    harden_summarization_middleware,
)


def _middleware(
    *,
    trim: int | None,
    sync_error: Exception | None = None,
    errors: list[Exception] | None = None,
    seen: list[int | None] | None = None,
) -> SimpleNamespace:
    helper = SimpleNamespace(trim_tokens_to_summarize=trim)
    pending = list(errors or [])

    def _fail() -> None:
        if sync_error is not None:
            raise sync_error
        if pending:
            raise pending.pop(0)

    def _create(_messages: object) -> str:
        if seen is not None:
            seen.append(helper.trim_tokens_to_summarize)
        _fail()
        return "summary"

    async def _acreate(_messages: object) -> str:
        if seen is not None:
            seen.append(helper.trim_tokens_to_summarize)
        _fail()
        return "summary"

    return SimpleNamespace(_lc_helper=helper, _create_summary=_create, _acreate_summary=_acreate)


def _upstream_apply(messages: list[object], event: dict[str, object] | None) -> list[object]:
    """The upstream out-of-range behavior: keep only the summary."""
    if event is None:
        return list(messages)
    summary = event["summary_message"]
    cutoff = event["cutoff_index"]
    assert isinstance(cutoff, int)
    if cutoff > len(messages):
        return [summary]
    return [summary, *messages[cutoff:]]


def _cutoff_middleware() -> SimpleNamespace:
    helper = SimpleNamespace(trim_tokens_to_summarize=SUMMARY_INPUT_TOKEN_LIMIT)

    async def _acreate(_messages: object) -> str:
        return "summary"

    return SimpleNamespace(
        _lc_helper=helper,
        _create_summary=lambda _messages: "summary",
        _acreate_summary=_acreate,
        _apply_event_to_messages=_upstream_apply,
    )


def test_cutoff_overflow_keeps_recent_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OCTOP_SUMMARY_FALLBACK_KEEP", "20")
    mw = _cutoff_middleware()
    harden_summarization_middleware(mw)
    messages = [SimpleNamespace(type="human", content=str(index)) for index in range(264)]
    event = {"summary_message": SimpleNamespace(type="system", content="sum"), "cutoff_index": 296}
    result = mw._apply_event_to_messages(messages, event)
    assert len(result) == 21
    assert result[0] is event["summary_message"]
    assert result[-1] is messages[-1]


def test_cutoff_overflow_on_empty_history_keeps_summary_only() -> None:
    mw = _cutoff_middleware()
    harden_summarization_middleware(mw)
    summary = SimpleNamespace(type="system", content="sum")
    result = mw._apply_event_to_messages([], {"summary_message": summary, "cutoff_index": 5})
    assert result == [summary]


def test_cutoff_equal_to_message_count_stays_summary_only() -> None:
    mw = _cutoff_middleware()
    harden_summarization_middleware(mw)
    messages = [SimpleNamespace(type="human", content="only")]
    summary = SimpleNamespace(type="system", content="sum")
    result = mw._apply_event_to_messages(messages, {"summary_message": summary, "cutoff_index": 1})
    assert result == [summary]


def test_cutoff_inside_the_list_is_unchanged() -> None:
    mw = _cutoff_middleware()
    harden_summarization_middleware(mw)
    messages = [SimpleNamespace(type="human", content=str(index)) for index in range(30)]
    event = {"summary_message": SimpleNamespace(type="system", content="sum"), "cutoff_index": 10}
    result = mw._apply_event_to_messages(messages, event)
    assert result[0] is event["summary_message"]
    assert result[1:] == messages[10:]


def test_cutoff_overflow_includes_the_tool_call_that_owns_a_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OCTOP_SUMMARY_FALLBACK_KEEP", "1")
    mw = _cutoff_middleware()
    harden_summarization_middleware(mw)
    messages = [
        SimpleNamespace(type="human", content="ask"),
        SimpleNamespace(type="ai", content="calling"),
        SimpleNamespace(type="tool", content="result"),
    ]
    event = {"summary_message": SimpleNamespace(type="system", content="sum"), "cutoff_index": 99}
    result = mw._apply_event_to_messages(messages, event)
    assert [message.type for message in result] == ["system", "ai", "tool"]


def test_caps_unset_summary_input() -> None:
    mw = _middleware(trim=None)
    harden_summarization_middleware(mw)
    assert mw._lc_helper.trim_tokens_to_summarize == SUMMARY_INPUT_TOKEN_LIMIT
    assert mw._create_summary([]) == "summary"


def test_keeps_explicit_summary_input_limit() -> None:
    mw = _middleware(trim=2000)
    harden_summarization_middleware(mw)
    assert mw._lc_helper.trim_tokens_to_summarize == 2000


def test_summary_failure_retries_then_uses_placeholder() -> None:
    seen: list[int | None] = []
    mw = _middleware(trim=None, sync_error=ContextOverflowError("prompt is too long"), seen=seen)
    harden_summarization_middleware(mw)
    assert mw._create_summary(["history"]) == SUMMARY_FALLBACK_TEXT
    assert seen == [SUMMARY_INPUT_TOKEN_LIMIT, SUMMARY_INPUT_RETRY_TOKEN_LIMIT]
    assert mw._lc_helper.trim_tokens_to_summarize == SUMMARY_INPUT_TOKEN_LIMIT


def test_summary_failure_skips_retry_when_window_already_small() -> None:
    seen: list[int | None] = []
    mw = _middleware(trim=2000, sync_error=ContextOverflowError("prompt is too long"), seen=seen)
    harden_summarization_middleware(mw)
    assert mw._create_summary(["history"]) == SUMMARY_FALLBACK_TEXT
    assert seen == [2000]


@pytest.mark.asyncio
async def test_async_summary_failure_uses_placeholder() -> None:
    seen: list[int | None] = []
    mw = _middleware(trim=None, sync_error=ContextOverflowError("prompt is too long"), seen=seen)
    harden_summarization_middleware(mw)
    assert await mw._acreate_summary(["history"]) == SUMMARY_FALLBACK_TEXT
    assert seen == [SUMMARY_INPUT_TOKEN_LIMIT, SUMMARY_INPUT_RETRY_TOKEN_LIMIT]


def test_rate_limit_failure_preserves_the_thread() -> None:
    mw = _middleware(trim=None, sync_error=RuntimeError("HTTP 429"))
    harden_summarization_middleware(mw)
    with pytest.raises(RuntimeError, match="HTTP 429"):
        mw._create_summary(["history"])


def test_rate_limit_after_overflow_preserves_the_thread() -> None:
    seen: list[int | None] = []
    mw = _middleware(
        trim=None,
        errors=[ContextOverflowError("prompt is too long"), RuntimeError("HTTP 429")],
        seen=seen,
    )
    harden_summarization_middleware(mw)
    with pytest.raises(RuntimeError, match="HTTP 429"):
        mw._create_summary(["history"])
    assert seen == [SUMMARY_INPUT_TOKEN_LIMIT, SUMMARY_INPUT_RETRY_TOKEN_LIMIT]
    assert mw._lc_helper.trim_tokens_to_summarize == SUMMARY_INPUT_TOKEN_LIMIT


@pytest.mark.asyncio
async def test_async_rate_limit_after_overflow_preserves_the_thread() -> None:
    mw = _middleware(
        trim=None,
        errors=[ContextOverflowError("prompt is too long"), RuntimeError("HTTP 429")],
    )
    harden_summarization_middleware(mw)
    with pytest.raises(RuntimeError, match="HTTP 429"):
        await mw._acreate_summary(["history"])
    assert mw._lc_helper.trim_tokens_to_summarize == SUMMARY_INPUT_TOKEN_LIMIT


def test_stale_index_with_resolvable_message_id_defers_to_upstream() -> None:
    """A cutoff id still in the list wins over the index-based approximation."""
    seen: list[dict[str, object]] = []

    def _id_aware_apply(messages: list[object], event: dict[str, object] | None) -> list[object]:
        assert event is not None
        seen.append(event)
        start = next(i for i, m in enumerate(messages) if getattr(m, "id", None) == event["cutoff_message_id"])
        return [event["summary_message"], *messages[start:]]

    mw = _cutoff_middleware()
    mw._apply_event_to_messages = _id_aware_apply
    harden_summarization_middleware(mw)
    messages = [SimpleNamespace(id=f"m{index}", type="human", content=str(index)) for index in range(30)]
    event = {
        "summary_message": SimpleNamespace(type="system", content="sum"),
        "cutoff_index": 296,  # stale: past the end of the list
        "cutoff_message_id": "m25",
    }
    result = mw._apply_event_to_messages(messages, event)
    assert seen == [event]
    assert result == [event["summary_message"], *messages[25:]]


def test_stale_index_with_missing_message_id_still_keeps_recent_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OCTOP_SUMMARY_FALLBACK_KEEP", "20")
    mw = _cutoff_middleware()
    harden_summarization_middleware(mw)
    messages = [SimpleNamespace(id=f"m{index}", type="human", content=str(index)) for index in range(30)]
    event = {
        "summary_message": SimpleNamespace(type="system", content="sum"),
        "cutoff_index": 296,
        "cutoff_message_id": "gone",
    }
    result = mw._apply_event_to_messages(messages, event)
    assert len(result) == 21
    assert result[-1] is messages[-1]


def _real_summarization_middleware(max_input_tokens: int = 100_000) -> Any:
    from deepagents.backends import StateBackend
    from deepagents.middleware.summarization import SummarizationMiddleware
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage

    model = FakeMessagesListChatModel(responses=[AIMessage(content="ok")])
    model.profile = {"max_input_tokens": max_input_tokens}
    return SummarizationMiddleware(
        model=model,
        backend=StateBackend(),
        trigger=("fraction", 0.85),
        keep=("fraction", 0.10),
        trim_tokens_to_summarize=SUMMARY_INPUT_TOKEN_LIMIT,
        truncate_args_settings={"trigger": ("fraction", 0.85), "keep": ("fraction", 0.10)},
    )


@pytest.mark.parametrize("use_message_id", [True, False])
def test_compaction_cutoff_keeps_parallel_tool_batch_intact(use_message_id: bool) -> None:
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    mw = harden_summarization_middleware(_real_summarization_middleware())
    calls = AIMessage(
        content=[{"type": "thinking", "thinking": "old", "signature": "old-signature"}],
        id="calls",
        usage_metadata={"input_tokens": 84_000, "output_tokens": 2_000, "total_tokens": 86_000},
        tool_calls=[
            {"name": "lookup", "args": {"key": "one"}, "id": "call-1"},
            {"name": "lookup", "args": {"key": "two"}, "id": "call-2"},
        ],
    )
    first = ToolMessage(content="first result", id="result-1", tool_call_id="call-1")
    second = ToolMessage(content="second result", id="result-2", tool_call_id="call-2")
    recent = HumanMessage(content="continue", id="recent")
    messages = [HumanMessage(content="older question", id="older"), calls, first, second, recent]
    summary = HumanMessage(content="summary")
    event = {
        "summary_message": summary,
        # Simulate a shifted index when the result ID can still be resolved.
        "cutoff_index": 8 if use_message_id else 3,
        "cutoff_message_id": second.id if use_message_id else None,
        "created_at_index": 10 if use_message_id else 5,
    }
    recorded_event = event.copy()

    result = mw._apply_event_to_messages(messages, event)

    assert [message.id for message in result] == [summary.id, calls.id, first.id, second.id, recent.id]
    assert [call["id"] for call in result[1].tool_calls] == [first.tool_call_id, second.tool_call_id]
    assert result[1].content == []  # Don't replay the older, conversation-bound signature.
    assert result[1].usage_metadata is None
    assert calls.usage_metadata["total_tokens"] == 86_000
    assert calls.content  # The persisted history and compaction event are not modified.
    assert event == recorded_event
    # A subsequent compaction must map the effective cutoff back to the same raw message.
    assert mw._compute_state_cutoff(event, result.index(recent), messages) == messages.index(recent)


def test_compaction_cutoff_skips_tool_results_when_the_parent_is_missing() -> None:
    from langchain_core.messages import HumanMessage, ToolMessage

    mw = harden_summarization_middleware(_real_summarization_middleware())
    result = ToolMessage(content="orphaned result", id="result", tool_call_id="gone")
    recent = HumanMessage(content="continue", id="recent")
    summary = HumanMessage(content="summary")
    event = {"summary_message": summary, "cutoff_index": 0, "cutoff_message_id": result.id}

    assert mw._apply_event_to_messages([result, recent], event) == [summary, recent]


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_prefix", [False, True])
async def test_auto_compaction_ignores_usage_from_before_the_summary(drop_prefix: bool) -> None:
    """A retained reply can still report a full window after a successful compact."""
    from unittest.mock import AsyncMock

    from langchain.agents.middleware import ModelRequest, ModelResponse
    from langchain_core.messages import AIMessage, HumanMessage

    mw = harden_summarization_middleware(_real_summarization_middleware())
    model = mw._lc_helper.model
    reply = AIMessage(
        content="answer",
        id="answer",
        response_metadata={"model_provider": model._get_ls_params()["ls_provider"]},
        usage_metadata={"input_tokens": 84_000, "output_tokens": 2_000, "total_tokens": 86_000},
    )
    # Above the 10% keep budget, well below the 85% trigger.
    kept = HumanMessage(content="word" * 12_000, id="kept")
    messages = [HumanMessage(content="old", id="old"), kept, reply, HumanMessage(content="next", id="next")]
    event = {
        "summary_message": HumanMessage(content="summary"),
        "cutoff_index": 1,
        "cutoff_message_id": kept.id,
        "created_at_index": 3,
    }
    if drop_prefix:
        messages = messages[1:]
    state = {"messages": messages, "_summarization_event": event}
    request = ModelRequest(model=model, messages=messages, state=state)
    handler = AsyncMock(return_value=ModelResponse(result=[AIMessage(content="ok")]))
    mw._aoffload_to_backend = AsyncMock(return_value="/history.md")
    mw._acreate_summary = AsyncMock(return_value="unnecessary summary")

    await mw.awrap_model_call(request, handler)

    mw._acreate_summary.assert_not_awaited()
    mw._aoffload_to_backend.assert_not_awaited()
    handler.assert_awaited_once()
    sent = handler.await_args.args[0].messages
    assert [m.content for m in sent] == ["summary", kept.content, "answer", "next"]
    assert reply.usage_metadata["total_tokens"] == 86_000
    assert messages[-2] is reply
    # Real growth must still trigger compaction, even immediately after a summary.
    assert mw._should_summarize(sent, 85_000)


@pytest.mark.parametrize(
    "boundary",
    [
        # The prefix was removed. The id now anchors one retained message at index zero.
        pytest.param({"cutoff_index": 2, "cutoff_message_id": "kept", "created_at_index": 3}, id="new-reply"),
        pytest.param({"cutoff_index": 0, "cutoff_message_id": "kept"}, id="legacy-event"),
        pytest.param({"cutoff_index": 0, "cutoff_message_id": "gone", "created_at_index": 2}, id="missing-anchor"),
    ],
)
def test_auto_compaction_preserves_usage_unless_known_to_predate_summary(boundary: dict[str, Any]) -> None:
    from langchain_core.messages import AIMessage, HumanMessage

    mw = harden_summarization_middleware(_real_summarization_middleware())
    reply = AIMessage(
        content="new reply",
        response_metadata={"model_provider": mw._lc_helper.model._get_ls_params()["ls_provider"]},
        usage_metadata={"input_tokens": 90_000, "output_tokens": 1, "total_tokens": 90_001},
    )
    messages = [HumanMessage(content="kept", id="kept"), reply, HumanMessage(content="next")]
    event = {"summary_message": HumanMessage(content="summary"), **boundary}
    effective = mw._apply_event_to_messages(messages, event)
    assert mw._should_summarize(effective, 100)
    assert mw._should_summarize(messages, 100)


def test_policy_overrides_trigger_keep_trim_and_argument_truncation(tmp_path: Path) -> None:
    config = HarnessAgentConfig(
        workspace_dir=tmp_path,
        summarization_trigger=("fraction", 0.5),
        summarization_keep=("fraction", 0.2),
        summarization_trim_tokens=3000,
    )
    mw = _real_summarization_middleware()
    apply_summarization_policy(mw, config)
    assert mw._lc_helper.trigger == ("fraction", 0.5)
    assert mw._lc_helper._trigger_clauses == [{"fraction": 0.5}]
    assert mw._lc_helper.keep == ("fraction", 0.2)
    assert mw._lc_helper.trim_tokens_to_summarize == 3000
    assert mw._truncate_args_trigger == ("fraction", 0.5)
    assert mw._truncate_args_keep == ("fraction", 0.2)


def test_default_policy_triggers_on_fraction_or_absolute_tokens(tmp_path: Path) -> None:
    wide = _real_summarization_middleware(1_000_000)
    apply_summarization_policy(wide, HarnessAgentConfig(workspace_dir=tmp_path))
    clauses = wide._lc_helper._trigger_clauses
    assert {"fraction": 0.80} in clauses
    assert {"tokens": 200_000} in clauses
    assert wide._truncate_args_trigger == ("fraction", 0.80)
    probe = [HumanMessage(content="x")]
    assert wide._lc_helper._should_summarize(probe, 120_000) is False
    assert wide._lc_helper._should_summarize(probe, 200_000) is True

    small = _real_summarization_middleware(100_000)
    apply_summarization_policy(small, HarnessAgentConfig(workspace_dir=tmp_path))
    assert small._lc_helper._should_summarize(probe, 80_000) is True


def test_default_keep_caps_large_windows_and_respects_small_ones(tmp_path: Path) -> None:
    body = "x" * 4_000
    messages = [HumanMessage(content=body) for _ in range(40)]

    wide = _real_summarization_middleware(1_000_000)
    apply_summarization_policy(wide, HarnessAgentConfig(workspace_dir=tmp_path))
    wide_cutoff = wide._determine_cutoff_index(messages)
    assert wide_cutoff > 0
    assert wide._lc_helper._partial_token_counter(messages[wide_cutoff:]) <= 15_000

    narrow = _real_summarization_middleware(32_000)
    apply_summarization_policy(narrow, HarnessAgentConfig(workspace_dir=tmp_path))
    narrow_cutoff = narrow._determine_cutoff_index(messages)
    assert narrow._lc_helper._partial_token_counter(messages[narrow_cutoff:]) <= 3_200

    explicit = _real_summarization_middleware(1_000_000)
    apply_summarization_policy(
        explicit,
        HarnessAgentConfig(workspace_dir=tmp_path, summarization_keep=("fraction", 0.10)),
    )
    # 40k tokens of history is under 10% of a 1M window, so an explicit keep does not cap at 15k.
    assert explicit._determine_cutoff_index(messages) == 0


def test_disabling_clears_the_auto_trigger_and_keeps_the_middleware(tmp_path: Path) -> None:
    config = HarnessAgentConfig(workspace_dir=tmp_path, summarization_enabled=False)
    mw = _real_summarization_middleware()
    apply_summarization_policy(mw, config)
    assert mw._lc_helper._trigger_clauses == []
    assert mw._truncate_args_trigger is None
    assert mw._lc_helper.keep == ("fraction", 0.10)


def test_summarization_config_round_trip_and_rejects_keep_above_trigger(tmp_path: Path) -> None:
    config = HarnessAgentConfig(
        workspace_dir=tmp_path,
        summarization_trigger=("fraction", 0.6),
        summarization_keep=("messages", 4),
        summarization_trim_tokens=2500,
    )
    loaded = HarnessAgentConfig.from_dict(config.to_dict())
    assert loaded.summarization_trigger == ("fraction", 0.6)
    assert loaded.summarization_keep == ("messages", 4)
    assert loaded.summarization_trim_tokens == 2500
    with pytest.raises(ValueError, match="less than"):
        HarnessAgentConfig(
            workspace_dir=tmp_path,
            summarization_trigger=("fraction", 0.4),
            summarization_keep=("fraction", 0.4),
        )


def test_cjk_history_triggers_compaction_within_524k_window(tmp_path: Path) -> None:
    mw = _real_summarization_middleware(524_288)
    mw._lc_helper.token_counter = count_tokens_with_recall
    mw._lc_helper._partial_token_counter = count_tokens_with_recall
    apply_summarization_policy(
        mw,
        HarnessAgentConfig(workspace_dir=tmp_path, summarization_trigger=("fraction", 0.70)),
    )
    # 520k Chinese characters: flat chars/4 would report ~130k (< 367k threshold) and never trigger.
    messages = [HumanMessage(content="测" * 520_000)]
    counted = mw._count_tokens(messages, None, None)
    assert counted >= int(524_288 * 0.70)
    assert mw._should_summarize(messages, counted) is True


def test_count_tokens_with_recall_handles_non_ascii_and_tools() -> None:
    chinese = count_tokens_with_recall([HumanMessage(content="中文测试" * 250)])
    ascii_same_len = count_tokens_with_recall([HumanMessage(content="abcd" * 250)])
    assert chinese > ascii_same_len * 2

    cyrillic = count_tokens_with_recall([HumanMessage(content="Привет" * 200)])
    assert cyrillic > count_tokens_with_recall([HumanMessage(content="abcdef" * 200)]) * 2

    tool = {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search Chinese documents in workspace",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }
    without_tools = count_tokens_with_recall([HumanMessage(content="hi")])
    with_tools = count_tokens_with_recall([HumanMessage(content="hi")], tools=[tool])
    assert with_tools > without_tools


def test_usage_metadata_triggers_without_matching_model_provider(tmp_path: Path) -> None:
    mw = _real_summarization_middleware(524_288)
    mw._lc_helper.token_counter = count_tokens_with_recall
    mw._lc_helper._partial_token_counter = count_tokens_with_recall
    apply_summarization_policy(
        mw,
        HarnessAgentConfig(workspace_dir=tmp_path, summarization_trigger=("fraction", 0.70)),
    )
    # No response_metadata["model_provider"] (common on OpenAI-compatible gateways).
    messages = [
        HumanMessage(content="short"),
        AIMessage(
            content="ok",
            usage_metadata={"input_tokens": 365_000, "output_tokens": 3_000, "total_tokens": 368_000},
        ),
        HumanMessage(content="继续"),
    ]
    estimated = mw._count_tokens(messages, None, None)
    assert estimated < 1_000
    assert mw._should_summarize(messages, estimated) is True


def test_usage_metadata_plus_large_tool_tail_triggers_before_next_model_call(tmp_path: Path) -> None:
    mw = _real_summarization_middleware(100_000)
    mw._lc_helper.token_counter = count_tokens_with_recall
    mw._lc_helper._partial_token_counter = count_tokens_with_recall
    apply_summarization_policy(
        mw,
        HarnessAgentConfig(workspace_dir=tmp_path, summarization_trigger=("fraction", 0.70)),
    )
    # Last AI turn was below 70k, then a large Chinese tool result pushes total over 70k.
    messages = [
        HumanMessage(content="read file"),
        AIMessage(
            content="",
            tool_calls=[{"id": "t1", "name": "read_file", "args": {"path": "a.md"}}],
            usage_metadata={"input_tokens": 55_000, "output_tokens": 200, "total_tokens": 55_200},
        ),
        ToolMessage(content="正" * 25_000, tool_call_id="t1"),
    ]
    estimated = mw._count_tokens(messages, None, None)
    assert estimated < 70_000
    assert mw._should_summarize(messages, estimated) is True


def test_stale_pre_compaction_usage_after_summary_does_not_retrigger_loop(tmp_path: Path) -> None:
    mw = _real_summarization_middleware(524_288)
    mw._lc_helper.token_counter = count_tokens_with_recall
    mw._lc_helper._partial_token_counter = count_tokens_with_recall
    apply_summarization_policy(
        mw,
        HarnessAgentConfig(workspace_dir=tmp_path, summarization_trigger=("fraction", 0.70)),
    )
    # Immediately after /compact, a kept AIMessage can still carry pre-compaction usage_metadata.
    stale_after_compact = [
        HumanMessage(content="summary of earlier turns", additional_kwargs={"lc_source": "summarization"}),
        AIMessage(
            content="kept reply",
            usage_metadata={"input_tokens": 400_000, "output_tokens": 1_000, "total_tokens": 401_000},
        ),
        HumanMessage(content="继续下一步"),
    ]
    estimated = mw._count_tokens(stale_after_compact, None, None)
    assert estimated < 1_000
    assert mw._should_summarize(stale_after_compact, estimated) is False

    # Once a post-compaction conversation genuinely grows back near the threshold, usage_metadata triggers again.
    regrown = [
        HumanMessage(content="summary", additional_kwargs={"lc_source": "summarization"}),
        HumanMessage(content="文" * 350_000),
        AIMessage(
            content="reply",
            usage_metadata={"input_tokens": 370_000, "output_tokens": 1_000, "total_tokens": 371_000},
        ),
        HumanMessage(content="next"),
    ]
    regrown_est = mw._count_tokens(regrown, None, None)
    assert regrown_est < int(524_288 * 0.70)
    assert mw._should_summarize(regrown, regrown_est) is True


def test_trusted_usage_prevents_early_compaction_and_rejects_broken_low_reports(tmp_path: Path) -> None:
    mw = _real_summarization_middleware(524_288)
    mw._lc_helper.token_counter = count_tokens_with_recall
    mw._lc_helper._partial_token_counter = count_tokens_with_recall
    apply_summarization_policy(
        mw,
        HarnessAgentConfig(workspace_dir=tmp_path, summarization_trigger=("fraction", 0.70)),
    )
    # 530k Chinese chars: heuristic estimates ~378k (> 367k), but an efficient tokenizer
    # reports 300k real tokens -> trust the real report and avoid premature compaction.
    efficient_model_messages = [
        HumanMessage(content="测" * 530_000),
        AIMessage(
            content="ok",
            usage_metadata={"input_tokens": 299_000, "output_tokens": 1_000, "total_tokens": 300_000},
        ),
    ]
    estimated = mw._count_tokens(efficient_model_messages, None, None)
    assert estimated > int(524_288 * 0.70)
    assert mw._should_summarize(efficient_model_messages, estimated) is False

    # If a gateway reports an implausibly tiny usage (< 40% of estimate), fall back to
    # the heuristic so compaction is not suppressed.
    broken_report_messages = [
        HumanMessage(content="测" * 530_000),
        AIMessage(
            content="ok",
            usage_metadata={"input_tokens": 500, "output_tokens": 100, "total_tokens": 600},
        ),
    ]
    assert mw._should_summarize(broken_report_messages, estimated) is True
