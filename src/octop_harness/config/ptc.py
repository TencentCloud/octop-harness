"""Declarative settings for the turn-scoped QuickJS PTC mode."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, cast

PTCMode = Literal["call", "turn", "thread"]

DEFAULT_PTC_TOOL_NAME = "eval"
DEFAULT_PTC_EXCLUDED_TOOLS: frozenset[str] = frozenset(
    {
        "execute",
        "task",
        "ask_user_question",
        "tool_search",
    }
)
_VALID_PTC_MODES: frozenset[str] = frozenset({"call", "turn", "thread"})


@dataclass
class PTCConfig:
    """Declarative configuration for the turn-scoped QuickJS PTC mode.

    When ``ptc_tools`` is empty (default), every visible non-excluded tool in
    the current turn (excluding ``eval``, ``task``, ``execute``,
    ``ask_user_question``, ``tool_search``, and ``interrupt_on`` tools) is
    exposed inside ``tools.*``. Set ``ptc_tools`` to narrow the allowlist.
    """

    enabled: bool = True
    mode: PTCMode = "turn"
    tool_name: str = DEFAULT_PTC_TOOL_NAME
    ptc_tools: tuple[str, ...] = ()
    excluded_tools: frozenset[str] = field(default_factory=lambda: DEFAULT_PTC_EXCLUDED_TOOLS)
    max_ptc_calls: int = 32
    timeout: float = 5.0
    memory_limit: int = 64 * 1024 * 1024
    max_result_chars: int = 4000
    max_snapshot_bytes: int | None = None
    capture_console: bool = True
    subagents: bool = False

    def __post_init__(self) -> None:
        mode = str(self.mode).strip().lower()
        if mode not in _VALID_PTC_MODES:
            raise ValueError(f"ptc mode must be one of {sorted(_VALID_PTC_MODES)}, got {self.mode!r}")
        self.mode = cast(PTCMode, mode)
        self.tool_name = str(self.tool_name or "").strip()
        if not self.tool_name:
            raise ValueError("ptc tool_name must be non-empty")
        self.ptc_tools = tuple(str(name).strip() for name in self.ptc_tools if str(name).strip())
        self.excluded_tools = frozenset(str(name).strip() for name in self.excluded_tools if str(name).strip())
        if isinstance(self.max_ptc_calls, bool) or not isinstance(self.max_ptc_calls, int) or self.max_ptc_calls < 1:
            raise ValueError("ptc max_ptc_calls must be a positive integer")
        if isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float)) or float(self.timeout) <= 0:
            raise ValueError("ptc timeout must be > 0")
        self.timeout = float(self.timeout)
        if isinstance(self.memory_limit, bool) or not isinstance(self.memory_limit, int) or self.memory_limit < 1:
            raise ValueError("ptc memory_limit must be a positive integer")
        if (
            isinstance(self.max_result_chars, bool)
            or not isinstance(self.max_result_chars, int)
            or self.max_result_chars < 1
        ):
            raise ValueError("ptc max_result_chars must be a positive integer")
        if self.max_snapshot_bytes is not None and (
            isinstance(self.max_snapshot_bytes, bool)
            or not isinstance(self.max_snapshot_bytes, int)
            or self.max_snapshot_bytes < 1
        ):
            raise ValueError("ptc max_snapshot_bytes must be a positive integer or None")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "tool_name": self.tool_name,
            "ptc_tools": list(self.ptc_tools),
            "excluded_tools": sorted(self.excluded_tools),
            "max_ptc_calls": self.max_ptc_calls,
            "timeout": self.timeout,
            "memory_limit": self.memory_limit,
            "max_result_chars": self.max_result_chars,
            "max_snapshot_bytes": self.max_snapshot_bytes,
            "capture_console": self.capture_console,
            "subagents": self.subagents,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PTCConfig:
        """Build a :class:`PTCConfig` from a dict produced by :meth:`to_dict`."""
        if not isinstance(data, dict):
            raise TypeError(f"PTCConfig.from_dict expected a dict, got {type(data).__name__}")
        raw_excluded = data.get("excluded_tools")
        excluded = (
            DEFAULT_PTC_EXCLUDED_TOOLS
            if raw_excluded is None
            else frozenset(str(name).strip() for name in raw_excluded if str(name).strip())
        )
        raw_ptc_tools = data.get("ptc_tools")
        ptc_tools = tuple(str(name).strip() for name in (raw_ptc_tools or ()) if str(name).strip())
        raw_snapshot = data.get("max_snapshot_bytes")
        return cls(
            enabled=bool(data.get("enabled", True)),
            mode=data.get("mode") or "turn",
            tool_name=str(data.get("tool_name") or DEFAULT_PTC_TOOL_NAME),
            ptc_tools=ptc_tools,
            excluded_tools=excluded,
            max_ptc_calls=int(data.get("max_ptc_calls", 32)),
            timeout=float(data.get("timeout", 5.0)),
            memory_limit=int(data.get("memory_limit", 64 * 1024 * 1024)),
            max_result_chars=int(data.get("max_result_chars", 4000)),
            max_snapshot_bytes=int(raw_snapshot) if raw_snapshot is not None else None,
            capture_console=bool(data.get("capture_console", True)),
            subagents=bool(data.get("subagents", False)),
        )


__all__ = [
    "DEFAULT_PTC_EXCLUDED_TOOLS",
    "DEFAULT_PTC_TOOL_NAME",
    "PTCConfig",
    "PTCMode",
]
