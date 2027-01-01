"""Turn-scoped QuickJS Programmatic Tool Calling (PTC) middleware.

Exposes ``CodeInterpreterMiddleware`` (from the optional ``[quickjs]`` extra)
only when ``configurable["conversation_mode"] == "ptc"``. In ``ask``, ``plan``,
and ``craft`` modes the ``eval`` tool is stripped from the model tool list, the
QuickJS system prompt is never injected, and direct ``eval`` calls are blocked.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Awaitable, Callable, Collection, Sequence
from contextvars import ContextVar
from typing import Any, cast

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langgraph.config import get_config
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from octop_harness.config.ptc import (
    DEFAULT_PTC_EXCLUDED_TOOLS,
    DEFAULT_PTC_TOOL_NAME,
    PTCConfig,
    PTCMode,
)
from octop_harness.middleware.conversation_mode import mode_from_configurable
from octop_harness.middleware.runtime import runtime_config
from octop_harness.middleware.turn_note import insert_turn_note

_INSTALL_HINT = (
    "PTC mode requires the optional `langchain-quickjs` dependency. Install with: pip install 'octop-harness[quickjs]'"
)
_PTC_UNAVAILABLE_NOTE = (
    "[turn note]\n"
    "PTC mode is selected, but the QuickJS interpreter (`langchain-quickjs`) is not installed "
    "in this runtime. Inform the user to install `octop-harness[quickjs]` (or switch back to "
    "Craft mode for standard tool calling)."
)

# Per-task active PTC allowlist so concurrent async turns on the same compiled
# graph never race over ``self._ptc`` on the shared middleware instance.
_ACTIVE_PTC_TOOLS: ContextVar[list[str] | None] = ContextVar("octop_ptc_active_tools", default=None)


def is_quickjs_available() -> bool:
    """True when the optional ``langchain-quickjs`` package is importable."""
    return importlib.util.find_spec("langchain_quickjs") is not None


def _tool_name(tool: Any) -> str:
    if isinstance(tool, BaseTool):
        return str(tool.name or "")
    if isinstance(tool, dict):
        fn = tool.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            return str(fn["name"])
        if tool.get("name"):
            return str(tool["name"])
        return ""
    return str(getattr(tool, "name", "") or "")


def _current_configurable() -> dict[str, Any]:
    try:
        cfg = get_config()
    except RuntimeError:
        return {}
    raw = cfg.get("configurable")
    return raw if isinstance(raw, dict) else {}


def _strip_tool_by_name(tools: Sequence[Any], name: str) -> list[Any]:
    return [tool for tool in tools if _tool_name(tool) != name]


def compute_ptc_allowlist(
    request_tools: Sequence[Any],
    *,
    config: PTCConfig,
    blocked_tools: Collection[str] = (),
) -> list[str]:
    """Compute the sorted list of tool names exposed as ``tools.*`` inside ``eval``.

    Excludes the REPL tool itself, reserved/high-risk defaults (``execute``,
    ``task``, ``ask_user_question``, ``tool_search``), ``config.excluded_tools``,
    and caller-supplied ``blocked_tools`` (such as ``interrupt_on`` gates).
    When ``config.ptc_tools`` is non-empty, only tools in that explicit set are
    kept.
    """
    denied: set[str] = {config.tool_name, "task", "tool_search"}
    denied.update(config.excluded_tools)
    denied.update(str(name).strip() for name in blocked_tools if str(name).strip())
    narrow = frozenset(config.ptc_tools) if config.ptc_tools else None

    selected: set[str] = set()
    for tool in request_tools:
        if not isinstance(tool, BaseTool):
            continue
        name = str(tool.name or "").strip()
        if not name or name in denied:
            continue
        if narrow is not None and name not in narrow:
            continue
        selected.add(name)
    return sorted(selected)


class _PTCUnavailableMiddleware(AgentMiddleware[Any, Any]):
    """Zero-dependency fallback mounted when ``langchain-quickjs`` is absent."""

    def _apply(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        configurable = runtime_config(request).get("configurable") or {}
        if not isinstance(configurable, dict):
            configurable = {}
        if mode_from_configurable(configurable) != "ptc":
            return request
        return request.override(messages=insert_turn_note(list(request.messages or []), _PTC_UNAVAILABLE_NOTE))

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        return handler(self._apply(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        return await handler(self._apply(request))


def build_ptc_middleware(
    *,
    config: PTCConfig | None = None,
    blocked_tools: Collection[str] = (),
) -> AgentMiddleware[Any, Any] | None:
    """Build the turn-scoped PTC middleware for ``HarnessAgent``.

    - ``config=PTCConfig(enabled=False)`` → returns ``None`` (disabled).
    - ``langchain-quickjs`` missing:
      - explicit ``config`` → raises ``ImportError`` with install instructions;
      - ``config=None`` (default) → returns a lightweight fallback middleware
        that stays silent outside ``ptc`` mode and emits a turn note in ``ptc``.
    - ``langchain-quickjs`` installed → returns a turn-scoped subclass of
      ``CodeInterpreterMiddleware`` that only exposes ``eval`` and injects the
      QuickJS/PTC system prompt when ``conversation_mode == "ptc"``.
    """
    if config is not None and not config.enabled:
        return None
    if not is_quickjs_available():
        if config is not None:
            raise ImportError(_INSTALL_HINT)
        return _PTCUnavailableMiddleware()

    effective = config if config is not None else PTCConfig()
    blocked_set = frozenset(str(name).strip() for name in blocked_tools if str(name).strip())

    from langchain_quickjs import CodeInterpreterMiddleware

    def _is_ptc_turn(request: ModelRequest[Any]) -> bool:
        configurable = runtime_config(request).get("configurable") or {}
        if not isinstance(configurable, dict):
            configurable = {}
        return mode_from_configurable(configurable) == "ptc"

    def _hide_eval(request: ModelRequest[Any]) -> ModelRequest[Any]:
        tools_in = list(request.tools or ())
        filtered = _strip_tool_by_name(tools_in, effective.tool_name)
        if len(filtered) != len(tools_in):
            return request.override(tools=filtered)
        return request

    def _blocked_eval_message(tool_call_id: str) -> ToolMessage:
        return ToolMessage(
            content=(
                f"Tool `{effective.tool_name}` is only available in ptc mode. "
                "Switch to PTC mode to run programmatic tool calling."
            ),
            tool_call_id=tool_call_id,
            status="error",
        )

    def _ptc_allowlist_for(request: ModelRequest[Any]) -> list[str]:
        return compute_ptc_allowlist(
            list(request.tools or ()),
            config=effective,
            blocked_tools=blocked_set,
        )

    def _get_ptc(self: Any) -> list[str | BaseTool] | None:
        active = _ACTIVE_PTC_TOOLS.get()
        if active is not None:
            return list(active)
        return cast(list[str | BaseTool], self._default_ptc)

    def _set_ptc(self: Any, value: list[str | BaseTool] | None) -> None:
        self._default_ptc = [] if value is None else list(value)

    def _wrap_model_call(
        self: Any,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        if not _is_ptc_turn(request):
            return handler(_hide_eval(request))
        token = _ACTIVE_PTC_TOOLS.set(_ptc_allowlist_for(request))
        try:
            response: ModelResponse[Any] = CodeInterpreterMiddleware.wrap_model_call(self, request, handler)
            return response
        finally:
            _ACTIVE_PTC_TOOLS.reset(token)

    async def _awrap_model_call(
        self: Any,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        if not _is_ptc_turn(request):
            return await handler(_hide_eval(request))
        token = _ACTIVE_PTC_TOOLS.set(_ptc_allowlist_for(request))
        try:
            response: ModelResponse[Any] = await CodeInterpreterMiddleware.awrap_model_call(self, request, handler)
            return response
        finally:
            _ACTIVE_PTC_TOOLS.reset(token)

    def _wrap_tool_call(
        self: Any,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        name = str(request.tool_call.get("name") or "")
        if name == effective.tool_name and mode_from_configurable(_current_configurable()) != "ptc":
            return _blocked_eval_message(str(request.tool_call.get("id") or ""))
        return handler(request)

    async def _awrap_tool_call(
        self: Any,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        name = str(request.tool_call.get("name") or "")
        if name == effective.tool_name and mode_from_configurable(_current_configurable()) != "ptc":
            return _blocked_eval_message(str(request.tool_call.get("id") or ""))
        return await handler(request)

    # Built dynamically so ``mypy --strict`` passes both with and without the
    # optional ``[quickjs]`` extra installed (avoids ``disallow_subclassing_any``
    # vs ``unused-ignore`` divergence).
    turn_scoped_cls = type(
        "_TurnScopedPTCMiddleware",
        (CodeInterpreterMiddleware,),
        {
            "__doc__": "Gate QuickJS ``eval`` and dynamic ``tools.*`` allowlists to ``ptc`` mode.",
            "_ptc": property(_get_ptc, _set_ptc),
            "wrap_model_call": _wrap_model_call,
            "awrap_model_call": _awrap_model_call,
            "wrap_tool_call": _wrap_tool_call,
            "awrap_tool_call": _awrap_tool_call,
        },
    )

    return cast(
        AgentMiddleware[Any, Any],
        turn_scoped_cls(
            ptc=[],
            mode=effective.mode,
            tool_name=effective.tool_name,
            max_ptc_calls=effective.max_ptc_calls,
            timeout=effective.timeout,
            memory_limit=effective.memory_limit,
            max_result_chars=effective.max_result_chars,
            max_snapshot_bytes=effective.max_snapshot_bytes,
            capture_console=effective.capture_console,
            subagents=effective.subagents,
        ),
    )


__all__ = [
    "DEFAULT_PTC_EXCLUDED_TOOLS",
    "DEFAULT_PTC_TOOL_NAME",
    "PTCConfig",
    "PTCMode",
    "build_ptc_middleware",
    "compute_ptc_allowlist",
    "is_quickjs_available",
]
