"""Add the current date to the outbound model request, not to stored history."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware.types import AgentMiddleware, ModelRequest, ModelResponse

from octop_harness.builtin.tools.current_time import current_date_note
from octop_harness.middleware.turn_note import insert_turn_note


class CurrentDateMiddleware(AgentMiddleware[Any, Any]):
    def __init__(self, *, default_timezone: str | None, language: str) -> None:
        self._default_timezone = default_timezone
        self._language = language

    def _with_date(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        note = current_date_note(self._default_timezone, language=self._language)
        return request.override(messages=insert_turn_note(request.messages, note))

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        return handler(self._with_date(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        return await handler(self._with_date(request))
