"""Merge the invocation's clock into the outgoing turn note, outside graph state."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse

from octop_harness.middleware.runtime import current_configurable
from octop_harness.middleware.turn_note import insert_turn_note

# Double-underscore keys stay out of LangGraph checkpoint metadata.
TURN_TIME_KEY = "__octop_turn_time"


class CurrentTimeContextMiddleware(AgentMiddleware[Any, Any]):
    """Keep the same time reference across tool calls and model retries."""

    def __init__(self, *, language: str) -> None:
        self._language = language

    def _with_time(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        reference = current_configurable(request).get(TURN_TIME_KEY)
        if not reference:
            return request
        # Check the final visible tools after per-turn and agent restrictions.
        can_check = any(getattr(tool, "name", None) == "current_time" for tool in request.tools)
        if self._language == "en":
            note = (
                f"[turn note]\nTurn started: {reference}. Distinguish today from source dates. "
                "Brief acknowledgements need no time-of-day greeting."
            )
            if can_check:
                note += " For precise times, time zone conversions or long tasks, recheck with current_time."
        else:
            note = f"[本轮说明]\n本轮开始于 {reference}。请区分今天和资料发布日期。简短确认无需时段问候。"
            if can_check:
                note += "精确对时、时区换算或长任务请调用 current_time 核对。"
        return request.override(messages=insert_turn_note(request.messages, note))

    def wrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], ModelResponse[Any]]
    ) -> ModelResponse[Any]:
        return handler(self._with_time(request))

    async def awrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]]
    ) -> ModelResponse[Any]:
        return await handler(self._with_time(request))
