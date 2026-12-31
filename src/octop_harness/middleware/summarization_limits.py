"""Keep context compaction from resending an oversized history to the model.

deepagents' ``create_summarization_middleware`` leaves
``trim_tokens_to_summarize`` unset, so the summary call includes every evicted
message. Cap the summary input, and only degrade to a placeholder after a
provider explicitly reports that the reduced summary still exceeds its context
window. Other failures (including ordinary rate limits) leave the thread intact.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import AIMessage, ToolMessage

from octop_harness.context_usage import extract_usage_from_message

logger = logging.getLogger(__name__)

# Guard against stale pre-compaction usage_metadata surviving on a kept
# AIMessage (e.g. after /compact or a failed post-compaction model call).
_STALE_USAGE_RATIO = 3
# Reject implausibly tiny provider usage (e.g. gateways that omit cached
# prompt tokens) so a broken report cannot suppress compaction.
_MIN_TRUSTED_USAGE_RATIO = 0.4

SUMMARY_INPUT_TOKEN_LIMIT = 8000
SUMMARY_INPUT_RETRY_TOKEN_LIMIT = 4000
# Auto-compact when either line is reached. 80% still protects small windows;
# 200k stops a 1M window from waiting until ~800k.
DEFAULT_TRIGGER_FRACTION = 0.80
DEFAULT_TRIGGER_TOKENS = 200_000
# After auto-compact, keep 10% of the window but never more than 15k tokens.
DEFAULT_KEEP_FRACTION = 0.10
DEFAULT_KEEP_TOKENS = 15_000
SUMMARY_FALLBACK_KEEP = 20
SUMMARY_FALLBACK_TEXT = (
    "The earlier conversation was too large to summarize. "
    "Older messages were saved to the history file. "
    "Continue from the recent messages and that file; do not repeat finished tool calls."
)


def summary_fallback_keep() -> int:
    """How many recent messages to keep when a stored cutoff is past the list.

    ``OCTOP_SUMMARY_FALLBACK_KEEP`` overrides the default of 20. Invalid or
    non-positive values fall back to that default.
    """
    raw = os.environ.get("OCTOP_SUMMARY_FALLBACK_KEEP", "").strip()
    if not raw:
        return SUMMARY_FALLBACK_KEEP
    try:
        value = int(raw)
    except ValueError:
        logger.warning("ignoring invalid OCTOP_SUMMARY_FALLBACK_KEEP=%r", raw)
        return SUMMARY_FALLBACK_KEEP
    if value <= 0:
        return SUMMARY_FALLBACK_KEEP
    return value


def harden_summarization_middleware(mw: Any) -> Any:
    """Cap summary input and degrade only when the summary still overflows."""
    _install_cutoff_fallback(mw)
    helper = getattr(mw, "_lc_helper", None)
    if helper is not None:
        _install_usage_aware_trigger(helper)
    if helper is not None and getattr(helper, "trim_tokens_to_summarize", None) is None:
        helper.trim_tokens_to_summarize = SUMMARY_INPUT_TOKEN_LIMIT
    if helper is None or getattr(mw, "_octop_summary_fallback", False):
        return mw
    if not callable(getattr(mw, "_create_summary", None)) or not callable(getattr(mw, "_acreate_summary", None)):
        return mw

    mw._octop_summary_fallback = True
    orig_sync = mw._create_summary
    orig_async = mw._acreate_summary
    # One graph uses either the sync or the async summary path. Each lock keeps
    # the temporary smaller window from leaking into another call on that path.
    sync_lock = threading.Lock()
    async_lock = asyncio.Lock()

    def _create_summary(messages: Any) -> str:
        with sync_lock:
            return _summary_or_fallback(helper, orig_sync, messages)

    async def _acreate_summary(messages: Any) -> str:
        async with async_lock:
            return await _asummary_or_fallback(helper, orig_async, messages)

    mw._create_summary = _create_summary
    mw._acreate_summary = _acreate_summary
    return mw


def _install_cutoff_fallback(mw: Any) -> None:
    """Keep compacted history usable when a cutoff drifts or splits a tool batch."""
    original = getattr(mw, "_apply_event_to_messages", None)
    if not callable(original) or getattr(mw, "_octop_cutoff_fallback", False):
        return
    mw._octop_cutoff_fallback = True

    def _apply_event_to_messages(messages: Any, event: Any) -> list[Any]:
        return _apply_with_cutoff_fallback(original, messages, event)

    mw._apply_event_to_messages = _apply_event_to_messages
    compute = getattr(mw, "_compute_state_cutoff", None)
    if callable(compute):

        def _compute_state_cutoff(event: Any, effective_cutoff: int, messages: Any = None) -> int:
            # The next summary must translate its effective index using the
            # same boundary that produced the effective message list.
            if isinstance(event, dict) and messages is not None:
                cutoff = _resolve_cutoff(messages, event)
                if isinstance(cutoff, int):
                    event = _align_tool_cutoff(messages, event, cutoff)
            return compute(event, effective_cutoff, messages)  # type: ignore[no-any-return]

        mw._compute_state_cutoff = _compute_state_cutoff


def _resolve_cutoff(messages: list[Any], event: dict[str, Any]) -> int | None:
    cutoff_id = event.get("cutoff_message_id")
    if cutoff_id:
        for index, message in enumerate(messages):
            if getattr(message, "id", None) == cutoff_id:
                return index
    stored_index = event.get("cutoff_index")
    return stored_index if isinstance(stored_index, int) and not isinstance(stored_index, bool) else None


def _align_tool_cutoff(messages: list[Any], event: dict[str, Any], cutoff: int) -> dict[str, Any]:
    """Move a cutoff inside a tool batch to a boundary with no dangling results."""
    if not 0 <= cutoff < len(messages) or not isinstance(messages[cutoff], ToolMessage):
        return event

    start = cutoff
    while start > 0 and isinstance(messages[start - 1], ToolMessage):
        start -= 1
    end = cutoff + 1
    while end < len(messages) and isinstance(messages[end], ToolMessage):
        end += 1

    caller = messages[start - 1] if start else None
    results = [message.tool_call_id for message in messages[start:end]]
    # Keep the whole exchange if all results still have their declaring call.
    # Otherwise skip just the leading invalid batch; the stored history is untouched.
    if isinstance(caller, AIMessage) and sorted(call["id"] or "" for call in caller.tool_calls) == sorted(results):
        aligned = start - 1
    else:
        aligned = end

    # Match deepagents' ID-drift correction before replacing the cutoff with
    # an absolute index, so old reasoning is not restored and new reasoning
    # is not stripped. A re-included caller also predates the summary.
    created_at = event.get("created_at_index")
    stored_cutoff = event.get("cutoff_index")
    reasoning_boundary = created_at if isinstance(created_at, int) else cutoff
    if isinstance(created_at, int) and isinstance(stored_cutoff, int):
        reasoning_boundary += cutoff - stored_cutoff
    return {
        **event,
        "cutoff_index": aligned,
        "cutoff_message_id": None,
        "created_at_index": max(cutoff, reasoning_boundary),
    }


def _apply_with_cutoff_fallback(original: Callable[..., list[Any]], messages: Any, event: Any) -> list[Any]:
    if not isinstance(event, dict) or "summary_message" not in event or "cutoff_index" not in event:
        return original(messages, event)
    message_list = list(messages)
    cutoff = _resolve_cutoff(message_list, event)
    if cutoff is None:
        return original(messages, event)
    if cutoff > len(message_list):
        kept = _recent_messages(message_list, summary_fallback_keep())
        logger.warning(
            "Summarization cutoff_index %d exceeds message count %d; keeping summary plus %d recent messages",
            cutoff,
            len(message_list),
            len(kept),
        )
        return [event["summary_message"], *kept]
    aligned_event = _align_tool_cutoff(message_list, event, cutoff)
    effective = original(message_list, aligned_event)
    cutoff_id = event.get("cutoff_message_id")
    anchored = cutoff_id and any(getattr(message, "id", None) == cutoff_id for message in message_list)
    if anchored or not cutoff_id:
        stored_cutoff = event.get("cutoff_index")
        created_at = event.get("created_at_index")
        if type(stored_cutoff) is int and type(created_at) is int and 0 <= stored_cutoff < created_at:
            _ignore_pre_summary_usage(effective, aligned_event["cutoff_index"], aligned_event.get("created_at_index"))
    return effective


def _ignore_pre_summary_usage(effective: list[Any], cutoff: Any, created: Any) -> None:
    """Keep a retained reply's old window size from triggering another summary.

    LangChain checks the last AI reply as well as the current token estimate.
    Only mask usage on the effective copy, never on the checkpoint message.
    """
    if type(cutoff) is not int or type(created) is not int or not 0 <= cutoff < created:
        return
    # The summary occupies slot zero. The number retained stays the same
    # when deepagents resolves the cutoff by id after a prefix was removed.
    retained = created - cutoff
    if retained >= len(effective):
        return
    for index in range(len(effective) - 1, 0, -1):
        message = effective[index]
        if isinstance(message, AIMessage):
            if index <= retained and message.usage_metadata:
                effective[index] = message.model_copy(update={"usage_metadata": None})
            return


def _recent_messages(messages: list[Any], keep: int) -> list[Any]:
    """Return the last ``keep`` messages, extended backward to a non-tool turn."""
    if keep <= 0 or not messages:
        return []
    start = max(0, len(messages) - keep)
    while start > 0 and _is_tool_message(messages[start]):
        start -= 1
    return messages[start:]


def _is_tool_message(message: Any) -> bool:
    if getattr(message, "type", None) == "tool":
        return True
    return type(message).__name__ == "ToolMessage"


def _summary_or_fallback(helper: Any, call: Callable[[Any], str], messages: Any) -> str:
    try:
        return call(messages)
    except Exception as exc:
        if not _is_context_overflow(exc):
            raise
        logger.warning("conversation summary failed (%s); retrying with a smaller window", type(exc).__name__)
        if not _use_smaller_window(helper):
            return SUMMARY_FALLBACK_TEXT
        previous = helper.trim_tokens_to_summarize
        helper.trim_tokens_to_summarize = SUMMARY_INPUT_RETRY_TOKEN_LIMIT
        try:
            return call(messages)
        except Exception as retry_exc:
            return _placeholder_after_overflow(retry_exc)
        finally:
            helper.trim_tokens_to_summarize = previous


async def _asummary_or_fallback(
    helper: Any,
    call: Callable[[Any], Awaitable[str]],
    messages: Any,
) -> str:
    try:
        return await call(messages)
    except Exception as exc:
        if not _is_context_overflow(exc):
            raise
        logger.warning("conversation summary failed (%s); retrying with a smaller window", type(exc).__name__)
        if not _use_smaller_window(helper):
            return SUMMARY_FALLBACK_TEXT
        previous = helper.trim_tokens_to_summarize
        helper.trim_tokens_to_summarize = SUMMARY_INPUT_RETRY_TOKEN_LIMIT
        try:
            return await call(messages)
        except Exception as retry_exc:
            return _placeholder_after_overflow(retry_exc)
        finally:
            helper.trim_tokens_to_summarize = previous


def _placeholder_after_overflow(exc: Exception) -> str:
    """Use the placeholder only when the smaller window still overflows."""
    if not _is_context_overflow(exc):
        raise exc
    logger.warning(
        "conversation summary failed after a smaller window (%s); using a placeholder",
        type(exc).__name__,
    )
    return SUMMARY_FALLBACK_TEXT


def _use_smaller_window(helper: Any) -> bool:
    current = getattr(helper, "trim_tokens_to_summarize", None)
    return not isinstance(current, int) or current > SUMMARY_INPUT_RETRY_TOKEN_LIMIT


def build_configured_summarization_middleware(
    factory: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    config: Any,
) -> Any:
    """Build one summarization middleware and apply host compaction settings."""
    from octop_harness.middleware.memory_recall import count_tokens_with_recall

    kwargs.setdefault("token_counter", count_tokens_with_recall)
    trim = getattr(config, "summarization_trim_tokens", None)
    if isinstance(trim, int) and not isinstance(trim, bool):
        kwargs["trim_tokens_to_summarize"] = trim
    else:
        kwargs.setdefault("trim_tokens_to_summarize", SUMMARY_INPUT_TOKEN_LIMIT)
    middleware = harden_summarization_middleware(factory(*args, **kwargs))
    apply_summarization_policy(middleware, config)
    return middleware


def apply_summarization_policy(middleware: Any, config: Any) -> None:
    """Retune one deepagents summarization middleware from ``HarnessAgentConfig``.

    deepagents' factory ignores caller trigger/keep and bakes in
    ``compute_summarization_defaults``. Apply the host overrides after that
    factory returns, including the tool-argument truncation thresholds.

    Disabling clears the auto trigger. The middleware stays in the stack so a
    stored summary is still applied, and ``/compact`` can reuse this instance.
    """
    helper = getattr(middleware, "_lc_helper", None)
    if helper is None:
        return
    _install_usage_aware_trigger(helper)
    if getattr(config, "summarization_enabled", True) is False:
        _install_trigger(helper, None)
        if hasattr(middleware, "_truncate_args_trigger"):
            middleware._truncate_args_trigger = None
        return

    trigger = getattr(config, "summarization_trigger", None)
    keep = getattr(config, "summarization_keep", None)
    if trigger is not None:
        _install_trigger(helper, trigger)
        if hasattr(middleware, "_truncate_args_trigger"):
            middleware._truncate_args_trigger = trigger
    else:
        _install_trigger(
            helper,
            [("fraction", DEFAULT_TRIGGER_FRACTION), ("tokens", DEFAULT_TRIGGER_TOKENS)],
        )
        # Argument truncation accepts one pair, not an OR list. Match the fraction line.
        if hasattr(middleware, "_truncate_args_trigger"):
            middleware._truncate_args_trigger = ("fraction", DEFAULT_TRIGGER_FRACTION)
    if keep is not None:
        helper.keep = helper._validate_context_size(keep, "keep")
        if hasattr(middleware, "_truncate_args_keep"):
            middleware._truncate_args_keep = keep
    else:
        _install_default_keep_cap(helper)
    trim = getattr(config, "summarization_trim_tokens", None)
    if isinstance(trim, int) and not isinstance(trim, bool):
        helper.trim_tokens_to_summarize = trim


def _install_default_keep_cap(helper: Any) -> None:
    """Keep ``min(10% of the window, 15_000 tokens)`` while the default fraction is in force.

    An explicit keep, including the temporary message keep used by ``/compact``,
    bypasses the cap because ``helper.keep`` is no longer the default fraction.
    """
    if getattr(helper, "_octop_keep_token_cap", False):
        return
    original = helper._determine_cutoff_index

    def _determine_cutoff_index(messages: list[Any]) -> int:
        if helper.keep != ("fraction", DEFAULT_KEEP_FRACTION):
            return int(original(messages))
        window = helper._get_profile_limits()
        if not isinstance(window, int) or window <= 0:
            return int(original(messages))
        target = min(max(int(window * DEFAULT_KEEP_FRACTION), 1), DEFAULT_KEEP_TOKENS)
        previous = helper.keep
        helper.keep = ("tokens", target)
        try:
            return int(original(messages))
        finally:
            helper.keep = previous

    helper._determine_cutoff_index = _determine_cutoff_index
    helper._octop_keep_token_cap = True


def _install_trigger(helper: Any, trigger: Any) -> None:
    copied = helper._copy_trigger(trigger)
    helper.trigger = copied
    helper._trigger_clauses = helper._normalize_trigger(copied)
    helper._trigger_conditions = helper._legacy_trigger_conditions(copied)


def _install_usage_aware_trigger(helper: Any) -> None:
    """Supplement approximate trigger counts with provider-reported usage + tail delta.

    Only wraps ``_should_summarize`` so slice counters (``keep`` cutoff,
    ``trim_tokens_to_summarize``, argument truncation) stay strictly additive.
    """
    if getattr(helper, "_octop_usage_aware_trigger", False):
        return
    original = getattr(helper, "_should_summarize", None)
    if not callable(original):
        return

    def _should_summarize(messages: list[Any], total_tokens: int) -> bool:
        counter = getattr(helper, "_partial_token_counter", None) or getattr(helper, "token_counter", None)
        reported = _reported_context_tokens(messages, total_tokens, counter)
        if reported > 0 and (total_tokens <= 0 or reported >= total_tokens * _MIN_TRUSTED_USAGE_RATIO):
            effective_tokens = reported
        else:
            effective_tokens = total_tokens
        return bool(original(messages, effective_tokens))

    helper._should_summarize = _should_summarize
    helper._octop_usage_aware_trigger = True


def _is_ai_message(message: Any) -> bool:
    if getattr(message, "type", None) == "ai":
        return True
    return type(message).__name__ == "AIMessage"


def _is_summary_message(message: Any) -> bool:
    extra = getattr(message, "additional_kwargs", None)
    return isinstance(extra, dict) and extra.get("lc_source") == "summarization"


def _reported_context_tokens(
    messages: list[Any],
    estimated_total: int,
    token_counter: Callable[[list[Any]], int] | None,
) -> int:
    """Estimate current context pressure from the latest AI usage_metadata + newer tail."""
    if not messages:
        return 0
    last_summary_idx = -1
    for idx, msg in enumerate(messages):
        if _is_summary_message(msg):
            last_summary_idx = idx

    last_ai_idx = -1
    last_usage: dict[str, int] | None = None
    for idx in range(len(messages) - 1, last_summary_idx, -1):
        msg = messages[idx]
        if not _is_ai_message(msg):
            continue
        usage = extract_usage_from_message(msg)
        if usage is not None and usage["input_tokens"] > 0:
            last_ai_idx = idx
            last_usage = usage
            break

    if last_usage is None:
        return 0

    reported = last_usage["input_tokens"] + last_usage["output_tokens"]
    if last_summary_idx >= 0 and estimated_total > 0 and reported > estimated_total * _STALE_USAGE_RATIO:
        return 0

    tail = messages[last_ai_idx + 1 :]
    tail_tokens = int(token_counter(tail)) if tail and callable(token_counter) else 0
    return reported + tail_tokens


def _is_context_overflow(exc: Exception) -> bool:
    """Match provider context-limit errors without treating ordinary 429s as data loss."""
    if isinstance(exc, ContextOverflowError):
        return True
    status = getattr(exc, "status_code", None)
    if status not in {400, 413, 422}:
        return False
    text = str(exc).lower()
    return any(
        marker in text
        for marker in (
            "context_length_exceeded",
            "maximum context length",
            "exceeds the context window",
            "exceeds the available context size",
            "context window exceeded",
            "context limit exceeded",
            "input tokens exceed",
            "prompt is too long",
        )
    )
