"""Inbound ACP helpers shared by the v1 and v2 stdio servers.

Protocol-specific request shapes and error codes stay in each server. These
helpers cover the checks both versions must apply the same way.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

logger = logging.getLogger(__name__)

ExpertResolver = Callable[[str], Any | Awaitable[Any]]

ALLOW_OPTION_ID = "allow"
REJECT_OPTION_ID = "reject"
REJECTED_MESSAGE = "The user rejected this action in the ACP client."
UNANSWERABLE_MESSAGE = "The ACP client cannot answer this request. Ask the user in plain text instead."


def reject_system_prompt(kwargs: dict[str, Any]) -> None:
    """Refuse a supplied system prompt. This agent does not advertise that capability."""
    if kwargs.get("system_prompt") is None and kwargs.get("systemPrompt") is None:
        return
    from acp.exceptions import RequestError

    raise RequestError.invalid_params({"reason": "systemPrompt is not supported"})


def bind_experts(
    harness: Any | None,
    *,
    agent_id: str,
    experts: Sequence[Any] | None,
    resolve_harness: ExpertResolver | None,
) -> tuple[tuple[Any, ...], str, ExpertResolver | None]:
    """Validate the expert list and return ``(experts, default id, resolver)``."""
    expert_list = tuple(experts or ())
    if expert_list:
        values = [item.value for item in expert_list]
        if len(set(values)) != len(values):
            raise ValueError("ACP expert option values must be unique")
        default = agent_id or values[0]
        if default not in values:
            raise ValueError(f"default agent_id {default!r} is not in experts")
        if resolve_harness is None and harness is None:
            raise ValueError("multi-expert ACP requires resolve_harness or a default harness")
        return expert_list, default, resolve_harness
    if harness is None:
        raise ValueError("harness is required when experts are not provided")
    return (), agent_id, None


def acp_thread_id(session_id: str, expert_id: str, *, multi_expert: bool) -> str:
    """Map an ACP session to the harness checkpoint thread."""
    if multi_expert and expert_id:
        return f"acp:{session_id}:{expert_id}"
    return session_id


async def call_resolver(resolve_harness: ExpertResolver, expert_id: str) -> Any:
    """Call a sync or async expert resolver."""
    harness = resolve_harness(expert_id)
    if inspect.isawaitable(harness):
        return await harness
    return harness


def require_bound_harness(harness: Any) -> Any:
    """Return *harness*, or raise when the session has none bound."""
    if harness is None:
        from acp.exceptions import RequestError

        raise RequestError.internal_error({"reason": "no harness bound for ACP session"})
    return harness


def refuse_unusable_cwd(cwd: str, reason: str | None) -> None:
    """Raise when the expert cannot use the session working directory."""
    if reason is None:
        return
    from acp.exceptions import RequestError

    raise RequestError.invalid_params({"cwd": cwd, "reason": reason})


async def permission_allowed(
    ask: asyncio.Future[Any],
    cancel_event: asyncio.Event,
    *,
    session_id: str,
    log_label: str,
) -> bool | None:
    """Wait for a permission answer, or ``None`` when the turn is cancelled.

    A failed request is a denial. Cancelling the turn cancels the pending ask
    so the client receives ``$/cancel_request``.
    """
    stop = asyncio.ensure_future(cancel_event.wait())
    try:
        await asyncio.wait({ask, stop}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stop.cancel()
    if cancel_event.is_set() or not ask.done():
        if not ask.done():
            ask.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await ask
        return None
    try:
        response = ask.result()
    except Exception:
        logger.warning("%s: permission request failed for session=%s", log_label, session_id, exc_info=True)
        return False
    outcome = getattr(response, "outcome", None)
    return getattr(outcome, "outcome", "") == "selected" and getattr(outcome, "option_id", "") == ALLOW_OPTION_ID
