"""Forced conversation compaction (SummarizationMiddleware offload + summary).

deepagents auto-summarizes when fraction/token thresholds are hit. Slash
``/compact`` needs the same offload + summary path on demand, without waiting
for the auto trigger and without starting a new thread.

Force policy is intentionally **more aggressive** than auto-compaction:
auto keeps about 10% of the window (capped at 15k tokens); ``/compact``
keeps only the last user turn and shortens large tool results in that turn.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from typing import Any, cast

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables.config import RunnableConfig, var_child_runnable_config

from octop_harness.backends.utils import DEFENSIVE_OP_ERRORS
from octop_harness.context_usage import (
    conversation_tokens_from_messages,
    estimate_tokens,
    message_content_text,
)
from octop_harness.middleware.memory_recall import replay_recall_snapshots

logger = logging.getLogger(__name__)

# Historical message-count keep. Manual /compact now keeps the last user turn
# instead. The constant stays so older callers and tests can still import it.
FORCE_KEEP_MESSAGES = 6
# One older exchange plus the last turn is enough to be worth a summary.
MIN_EFFECTIVE_MESSAGES = 3
# Avoid "summarized 1 message" no-ops that feel broken.
MIN_SUMMARIZE_MESSAGES = 2
# Kept tool results longer than this are replaced with a short note. The full
# text is written into the conversation history file first.
TOOL_RESULT_CHAR_LIMIT = 2_000


@dataclass(frozen=True)
class CompactModelFailure:
    """A failed summary candidate and a safe, displayable reason code."""

    model_ref: str
    reason: str

    @classmethod
    def from_error(cls, ref: str, exc: Exception) -> CompactModelFailure:
        status = getattr(exc, "status_code", None)
        if isinstance(status, int) and 400 <= status < 600:
            return cls(ref, f"http_{status}")
        if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
            return cls(ref, "timeout")
        return cls(ref, "summary_failed")


@dataclass(frozen=True)
class CompactResult:
    """Outcome of :meth:`HarnessAgent.acompact_conversation`."""

    ok: bool
    summarized_count: int = 0
    preserved_count: int = 0
    file_path: str | None = None
    reason: str = "ok"  # ok | nothing_to_compact | unavailable | error
    error: str | None = None
    removed_tokens: int = 0
    """Estimated prompt tokens the offloaded messages occupied, minus the summary.

    Compaction makes no model call, so callers holding a context-usage
    snapshot have no fresh provider number to refresh it with; this is the
    delta they can subtract instead. Estimate, not a provider count.
    """
    display_path: str | None = None
    """POSIX workspace-relative path for UI (no host drive / home / backslashes)."""
    model_ref: str | None = None
    """Model that actually generated the summary, including on a later persistence failure."""
    model_failures: tuple[CompactModelFailure, ...] = ()
    failure_stage: str | None = None


def display_offload_path(file_path: str | None, session_id: str = "") -> str:
    """Workspace-relative POSIX path for a compact offload file.

    Accepts POSIX or Windows host paths on any OS (including ``\\\\?\\``
    extended paths). ``pathlib.Path`` on Linux treats ``C:\\Users\\...`` as a
    single name, so this slash-normalizes first and never uses host ``Path``.
    """
    raw = str(file_path or "").strip()
    if raw:
        relative = _history_relative_from_host_path(raw)
        if relative:
            return relative
    if session_id:
        return f"conversation_history/{session_id}.md"
    return ""


def _history_relative_from_host_path(raw_path: str) -> str:
    normalized = raw_path.replace("\\", "/")
    if normalized.startswith("//?/"):
        normalized = normalized[4:]
    elif normalized.startswith("//"):
        # UNC //server/share/rest — drop the share prefix; keep looking
        # for conversation_history in the remaining segments.
        parts_unc = [part for part in normalized.split("/") if part]
        if len(parts_unc) >= 2:
            normalized = "/" + "/".join(parts_unc[2:])
    parts = [part for part in normalized.split("/") if part]
    if parts and len(parts[0]) == 2 and parts[0][1] == ":":
        parts = parts[1:]
    if "conversation_history" in parts:
        idx = parts.index("conversation_history")
        start = idx - 1 if idx > 0 and parts[idx - 1].startswith(".") else idx
        return "/".join(parts[start:])
    name = parts[-1] if parts else ""
    if name.endswith(".md"):
        return f"conversation_history/{name}"
    return ""


def _resolve_offload_backend(summarization_middleware: Any | None, backend: Any) -> Any:
    """Prefer the graph middleware's backend (workspace-scoped artifacts_root)."""
    if summarization_middleware is not None:
        mw_backend = getattr(summarization_middleware, "_backend", None)
        if mw_backend is not None and not callable(mw_backend):
            return mw_backend
    return backend


def _build_force_summarization_middleware(model: Any, backend: Any) -> Any:
    """Build a one-shot middleware with aggressive keep + the turn summary model."""
    from deepagents.middleware.summarization import (
        SummarizationMiddleware,
        compute_summarization_defaults,
    )

    from octop_harness.middleware.memory_recall import count_tokens_with_recall
    from octop_harness.middleware.summarization_limits import (
        SUMMARY_INPUT_TOKEN_LIMIT,
        harden_summarization_middleware,
    )

    defaults = compute_summarization_defaults(model)
    return harden_summarization_middleware(
        SummarizationMiddleware(
            model=model,
            backend=backend,
            # Cutoff is computed by ``_last_turn_cutoff``; this keep is unused.
            trigger=defaults["trigger"],
            keep=("messages", FORCE_KEEP_MESSAGES),
            token_counter=count_tokens_with_recall,
            trim_tokens_to_summarize=SUMMARY_INPUT_TOKEN_LIMIT,
            truncate_args_settings=defaults.get("truncate_args_settings"),
        )
    )


def _inherit_summary_budget(target: Any, source: Any) -> None:
    """Keep the expert's input limit on each request-local summary helper."""
    limit = getattr(getattr(source, "_lc_helper", None), "trim_tokens_to_summarize", None)
    if isinstance(limit, int):
        target._lc_helper.trim_tokens_to_summarize = limit


def _is_summarization_middleware(obj: Any) -> bool:
    name = getattr(obj, "serialized_name", None) or getattr(type(obj), "serialized_name", None)
    if name == "SummarizationMiddleware":
        return True
    cls_name = type(obj).__name__
    return "SummarizationMiddleware" in cls_name


def _has_reusable_helper(mw: Any) -> bool:
    """True when *mw* is a real SummarizationMiddleware we can temporarily retune."""
    helper = getattr(mw, "_lc_helper", None)
    keep = getattr(helper, "keep", None)
    return isinstance(keep, tuple) and len(keep) == 2


@contextmanager
def _force_policy(mw: Any, model: Any) -> Iterator[Any]:
    """Apply force keep + turn summary model on the graph MW; restore after."""
    helper = mw._lc_helper
    old_keep = helper.keep
    old_model = helper.model
    old_summary = helper._summary_model
    # Do not retune keep. Cutoff is the last user turn, and the auto keep cap
    # keys off the default fraction still stored here.
    helper.model = model
    bind_retry = getattr(model, "with_retry", None)
    helper._summary_model = bind_retry() if callable(bind_retry) else model
    try:
        yield mw
    finally:
        helper.keep = old_keep
        helper.model = old_model
        helper._summary_model = old_summary


def _resolve_offload_session_id(mw: Any, values: dict[str, Any]) -> str:
    """Reuse deepagents' history-file id so later auto-compacts append."""
    getter = getattr(mw, "_get_session_id", None)
    if callable(getter):
        sid = getter(values)
        if isinstance(sid, str) and sid:
            return sid
    existing = values.get("_summarization_session_id")
    if isinstance(existing, str) and existing:
        return existing
    return f"session_{uuid.uuid4().hex}"


def _partition_for_force(
    *,
    apply_mw: Any,
    force_mw: Any,
    messages: list[Any],
    event: Any,
) -> CompactResult | tuple[list[Any], list[Any], int]:
    """Return nothing-to-compact, or ``(to_summarize, preserved, cutoff)``."""
    effective = apply_mw._apply_event_to_messages(messages, event)
    if len(effective) < MIN_EFFECTIVE_MESSAGES:
        return CompactResult(ok=False, reason="nothing_to_compact")

    cutoff = _last_turn_cutoff(effective)
    cutoff = _safe_cutoff(force_mw, effective, cutoff)
    if cutoff <= 0:
        return CompactResult(ok=False, reason="nothing_to_compact")

    to_summarize, preserved = force_mw._partition_messages(effective, cutoff)
    if len(to_summarize) < MIN_SUMMARIZE_MESSAGES:
        return CompactResult(ok=False, reason="nothing_to_compact")
    return to_summarize, preserved, cutoff


def _last_turn_cutoff(messages: list[Any]) -> int:
    """Index of the last real user message. Everything before it is summarized."""
    last_human = 0
    found = False
    for index, message in enumerate(messages):
        if not isinstance(message, HumanMessage):
            continue
        source = (getattr(message, "additional_kwargs", None) or {}).get("lc_source")
        if source == "summarization":
            continue
        last_human = index
        found = True
    if not found:
        return 0
    return last_human


def _safe_cutoff(mw: Any, messages: list[Any], cutoff: int) -> int:
    """Do not split an assistant tool call from its tool results."""
    helper = getattr(mw, "_lc_helper", None)
    finder = getattr(helper, "_find_safe_cutoff_point", None)
    if not callable(finder) or cutoff <= 0 or cutoff >= len(messages):
        return cutoff
    return int(finder(messages, cutoff))


def _long_kept_tools(preserved: list[Any]) -> list[Any]:
    return [
        message
        for message in preserved
        if isinstance(message, ToolMessage)
        and len(message_content_text(getattr(message, "content", ""))) > TOOL_RESULT_CHAR_LIMIT
    ]


def _shorten_kept_tools(preserved: list[Any], path: str) -> tuple[list[Any], list[Any], int]:
    """Replace oversized kept tool results with a note. Return updates for the checkpoint."""
    note = (
        "[compact] Tool result shortened to save context. "
        f"Full output is in {path}. Re-read the source if you still need it."
    )
    updated: list[Any] = []
    rewritten: list[Any] = []
    removed = 0
    for message in preserved:
        text = message_content_text(getattr(message, "content", ""))
        if not isinstance(message, ToolMessage) or len(text) <= TOOL_RESULT_CHAR_LIMIT:
            updated.append(message)
            continue
        clone = message.model_copy(update={"content": note})
        removed += max(0, estimate_tokens(text) - estimate_tokens(note))
        updated.append(clone)
        rewritten.append(clone)
    return updated, rewritten, removed


async def _summary_attempt(mw: Any, messages: list[Any]) -> str:
    from octop_harness.middleware.summarization_limits import SUMMARY_FALLBACK_TEXT

    summary: str = await mw._acreate_summary(messages)
    if not summary.strip() or summary in (SUMMARY_FALLBACK_TEXT, "Previous conversation was too long to summarize."):
        raise ValueError("summary model did not produce a summary")
    return summary


async def _summarize_and_offload(
    *,
    work_mw: Any,
    offload_backend: Any,
    to_summarize: list[Any],
    extra_offload: list[Any],
    session_id: str,
    config: dict[str, Any],
    thread_id: str,
    model_ref: str | None,
    fallback: tuple[str, Callable[[], Any]] | None,
) -> CompactResult | tuple[Any, str, str | None, tuple[CompactModelFailure, ...]]:
    """Write history once, even if summary generation needs a second model."""
    token = var_child_runnable_config.set(cast(RunnableConfig, config))
    try:
        try:
            # Inline media must finish first (rewrites message content for both paths).
            # History offload and summary LLM are independent — run concurrently
            # (same as deepagents SummarizationMiddleware.abefore_model).
            offloaded = to_summarize
            aoffload_media = getattr(work_mw, "_aoffload_inline_media", None)
            if callable(aoffload_media):
                offloaded, _failed = await aoffload_media(offload_backend, to_summarize)

            archive: str | BaseException | None
            summary: str | BaseException
            archive, summary = await asyncio.gather(
                work_mw._aoffload_to_backend(
                    offload_backend,
                    [*offloaded, *extra_offload],
                    session_id,
                ),
                _summary_attempt(work_mw, offloaded),
                return_exceptions=True,
            )
        except Exception as exc:  # offload/summary failure degrades compaction; pylint: disable=broad-except
            logger.exception("acompact: summarization failed for thread=%s", thread_id)
            return CompactResult(ok=False, reason="error", failure_stage="offload", error=str(exc))
        for outcome in (archive, summary):
            if isinstance(outcome, BaseException) and not isinstance(outcome, Exception):
                raise outcome
        failures: tuple[CompactModelFailure, ...] = ()
        if isinstance(summary, Exception) and model_ref:
            failures = (CompactModelFailure.from_error(model_ref, summary),)
        if not isinstance(archive, str) or not archive:
            logger.error(
                "acompact: history offload failed for thread=%s; conversation not compacted",
                thread_id,
            )
            return CompactResult(
                ok=False,
                reason="error",
                failure_stage="offload",
                model_ref=model_ref if isinstance(summary, str) else None,
                model_failures=failures,
                error="history offload failed",
            )
        if isinstance(summary, Exception):
            if fallback is None:
                logger.error(
                    "acompact: summarization failed for thread=%s",
                    thread_id,
                    exc_info=summary,
                )
                return CompactResult(
                    ok=False, reason="error", failure_stage="summary", error=str(summary), model_failures=failures
                )
            model_ref, get_fallback = fallback
            try:
                fallback_mw = _build_force_summarization_middleware(get_fallback(), offload_backend)
                _inherit_summary_budget(fallback_mw, work_mw)
                fallback_config = {**config, "configurable": {**config["configurable"], "model": model_ref}}
                retry_token = var_child_runnable_config.set(cast(RunnableConfig, fallback_config))
                try:
                    summary = await _summary_attempt(fallback_mw, offloaded)
                finally:
                    var_child_runnable_config.reset(retry_token)
            except Exception as exc:
                return CompactResult(
                    ok=False,
                    reason="error",
                    failure_stage="summary",
                    error=str(exc),
                    model_failures=(*failures, CompactModelFailure.from_error(model_ref, exc)),
                )
        assert isinstance(summary, str)
        return archive, summary, model_ref, failures
    finally:
        var_child_runnable_config.reset(token)


async def _persist_compact_event(
    *,
    graph: Any,
    config: dict[str, Any],
    work_mw: Any,
    event: Any,
    cutoff: int,
    file_path: Any,
    summary: str,
    session_id: str,
    to_summarize: list[Any],
    preserved: list[Any],
    messages: list[Any],
    thread_id: str,
    messages_update: list[Any] | None = None,
    extra_removed: int = 0,
) -> CompactResult:
    summary_msg = work_mw._build_new_messages_with_path(summary, file_path)[0]
    removed_tokens = max(
        0,
        conversation_tokens_from_messages(replay_recall_snapshots(to_summarize))
        - estimate_tokens(message_content_text(getattr(summary_msg, "content", "")))
        + extra_removed,
    )
    state_cutoff = work_mw._compute_state_cutoff(event, cutoff, messages)
    # Same shape deepagents writes for auto-compaction (0.7.35+). Without
    # ``created_at_index`` the kept messages keep their Claude reasoning
    # blocks, which are bound to the conversation that was just summarized
    # away; ``cutoff_message_id`` keeps the cutoff correct if earlier messages
    # are ever removed.
    new_event = {
        "cutoff_index": state_cutoff,
        "cutoff_message_id": messages[state_cutoff].id if 0 <= state_cutoff < len(messages) else None,
        "summary_message": summary_msg,
        "file_path": file_path,
        "created_at_index": len(messages),
    }
    shown = display_offload_path(file_path, session_id) or None
    update: dict[str, Any] = {
        "_summarization_event": new_event,
        "_summarization_session_id": session_id,
    }
    if messages_update:
        update["messages"] = messages_update
    try:
        await graph.aupdate_state(config, update)
    except DEFENSIVE_OP_ERRORS as exc:
        logger.warning("acompact: aupdate_state failed for %r", thread_id, exc_info=True)
        return CompactResult(
            ok=False,
            reason="error",
            failure_stage="checkpoint",
            error=str(exc),
            summarized_count=len(to_summarize),
            preserved_count=len(preserved),
            file_path=file_path,
            display_path=shown,
        )
    return CompactResult(
        ok=True,
        reason="ok",
        summarized_count=len(to_summarize),
        preserved_count=len(preserved),
        file_path=file_path,
        display_path=shown,
        removed_tokens=removed_tokens,
    )


async def force_compact_thread(
    *,
    graph: Any,
    backend: Any,
    model: Any,
    thread_id: str,
    model_ref: str | None = None,
    summarization_middleware: Any | None = None,
    fallback: tuple[str, Callable[[], Any]] | None = None,
) -> CompactResult:
    """Summarize+offload older messages for *thread_id*; update ``_summarization_event``.

    Keeps the last user turn, shortens oversized tool results in that turn,
    and uses *model* for summary generation.
    Prefers the graph middleware (same backend / session id / apply-event)
    and only builds a one-shot instance when that MW is missing.
    Named model routes use request-local middleware with the expert input budget
    so concurrent conversations cannot overwrite each other's summary model.
    A failed summary can retry once with *fallback* without repeating the offload.
    """
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    if model_ref:
        config["configurable"]["model"] = model_ref

    try:
        state = await graph.aget_state(config)
    except DEFENSIVE_OP_ERRORS as exc:
        logger.warning("acompact: aget_state failed for %r", thread_id, exc_info=True)
        return CompactResult(ok=False, reason="unavailable", failure_stage="checkpoint", error=str(exc))

    values = getattr(state, "values", None) or {}
    if not isinstance(values, dict):
        values = {}
    messages = list(values.get("messages") or [])
    event = values.get("_summarization_event")

    graph_mw = summarization_middleware if _is_summarization_middleware(summarization_middleware) else None
    offload_backend = _resolve_offload_backend(graph_mw, backend)

    reuse = model_ref is None and graph_mw is not None and _has_reusable_helper(graph_mw)
    if reuse:
        mw_cm: Any = _force_policy(graph_mw, model)
    else:
        try:
            force_mw = _build_force_summarization_middleware(model, offload_backend)
            _inherit_summary_budget(force_mw, graph_mw)
        except DEFENSIVE_OP_ERRORS as exc:
            return CompactResult(ok=False, reason="unavailable", error=str(exc))
        mw_cm = nullcontext(force_mw)

    with mw_cm as work_mw:
        apply_mw = graph_mw if graph_mw is not None else work_mw
        prepared = _partition_for_force(apply_mw=apply_mw, force_mw=work_mw, messages=messages, event=event)
        if isinstance(prepared, CompactResult):
            return prepared
        to_summarize, preserved, cutoff = prepared
        session_id = _resolve_offload_session_id(work_mw, values)
        extra_offload = _long_kept_tools(preserved)
        produced = await _summarize_and_offload(
            work_mw=work_mw,
            offload_backend=offload_backend,
            to_summarize=to_summarize,
            extra_offload=extra_offload,
            session_id=session_id,
            config=config,
            thread_id=thread_id,
            model_ref=model_ref,
            fallback=fallback,
        )
        if isinstance(produced, CompactResult):
            return produced
        file_path, summary, used_ref, failures = produced
        shown = display_offload_path(file_path, session_id) or "the conversation history file"
        preserved, rewritten, tool_removed = _shorten_kept_tools(preserved, shown)
        result = await _persist_compact_event(
            graph=graph,
            config=config,
            work_mw=work_mw,
            event=event,
            cutoff=cutoff,
            file_path=file_path,
            summary=summary,
            session_id=session_id,
            to_summarize=to_summarize,
            preserved=preserved,
            messages=messages,
            thread_id=thread_id,
            messages_update=rewritten,
            extra_removed=tool_removed,
        )
        return replace(result, model_ref=used_ref, model_failures=failures)


__all__ = [
    "FORCE_KEEP_MESSAGES",
    "MIN_EFFECTIVE_MESSAGES",
    "MIN_SUMMARIZE_MESSAGES",
    "CompactModelFailure",
    "CompactResult",
    "display_offload_path",
    "force_compact_thread",
]
