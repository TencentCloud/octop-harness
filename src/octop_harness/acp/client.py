"""ACP client callback for delegated external agents."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, NoReturn

from octop_harness.acp.models import ACPRunnerConfig, SuspendedPermission
from octop_harness.acp.permission_mode import config_mode, parse_permission_mode, yolo_option_id
from octop_harness.acp.permissions import ACPPermissionAdapter

MessageHandler = Callable[[dict[str, Any], bool], Awaitable[None]]


@dataclass
class _PendingPermission:
    suspended: SuspendedPermission
    future: asyncio.Future[Any]


class ACPHostedClient:
    def __init__(
        self,
        *,
        runner_name: str,
        runner_config: ACPRunnerConfig,
        cwd: str,
    ) -> None:
        self.runner_name = runner_name
        self.tool_parse_mode = runner_config.tool_parse_mode
        self._permission_adapter = ACPPermissionAdapter(cwd=cwd)
        self._on_message: MessageHandler | None = None
        self._assistant_text = ""
        self._thought_text = ""
        # Waiting requests by tool call id, oldest first. An agent may ask for
        # several approvals in one turn, and each must get its own answer.
        self._pending: dict[str, _PendingPermission] = {}
        self._permission_seq = 0
        self._permission_requested = asyncio.Event()
        self.permission_mode = "ask"
        # Mode the agent last reported, so a mode it changed itself is noticed.
        self.current_mode_id: str | None = None

    def set_permission_mode(self, mode: str) -> None:
        self.permission_mode = parse_permission_mode(mode)

    @property
    def pending_permission(self) -> SuspendedPermission | None:
        """The oldest request still waiting for an answer."""
        for entry in self._pending.values():
            return entry.suspended
        return None

    @property
    def pending_permissions(self) -> list[SuspendedPermission]:
        return [entry.suspended for entry in self._pending.values()]

    @property
    def _permission_future(self) -> asyncio.Future[Any] | None:
        for entry in self._pending.values():
            return entry.future
        return None

    def find_pending_permission(self, tool_call_id: str | None = None) -> SuspendedPermission | None:
        entry = self._pending_entry(tool_call_id)
        return None if entry is None else entry.suspended

    def update_cwd(self, cwd: str) -> None:
        self._permission_adapter = ACPPermissionAdapter(cwd=cwd)

    def start_prompt(self, on_message: MessageHandler) -> None:
        self._on_message = on_message
        self._assistant_text = ""
        self._thought_text = ""
        # A request left over from an earlier turn can no longer be shown to anyone.
        self.cancel_pending_permissions()

    def resume_prompt(self, on_message: MessageHandler) -> None:
        self._on_message = on_message

    async def wait_for_permission_request(self) -> None:
        await self._permission_requested.wait()

    def resolve_permission(self, option_id: str, tool_call_id: str | None = None) -> None:
        """Answer one request. Without ``tool_call_id`` the oldest one is answered."""
        entry = self._pending_entry(tool_call_id)
        if entry is None:
            raise ValueError("No pending ACP permission request.")
        selected = self._permission_adapter.resolve_option_by_id(
            entry.suspended.options,
            option_id,
        )
        if selected is None:
            raise ValueError(
                "respond requires the exact selected permission option id from the provided options.",
            )
        self._settle(entry, self._permission_adapter.selected_response(selected))

    def cancel_permission(self, tool_call_id: str | None = None) -> None:
        """Answer one request with the ACP ``cancelled`` outcome."""
        entry = self._pending_entry(tool_call_id)
        if entry is None:
            raise ValueError("No pending ACP permission request.")
        self._settle(entry, self._permission_adapter.cancelled_response())

    def cancel_pending_permissions(self) -> int:
        """Answer every waiting request as cancelled, as ACP requires when a turn stops."""
        entries = list(self._pending.values())
        for entry in entries:
            self._settle(entry, self._permission_adapter.cancelled_response())
        return len(entries)

    async def request_permission(
        self,
        options: list[Any],
        session_id: str,
        tool_call: Any,
        **_: Any,
    ) -> Any:
        _session_id = session_id
        suspended = self._permission_adapter.build_suspended_permission(
            runner=self.runner_name,
            tool_call=tool_call,
            options=options,
        )
        event = {
            "type": "permission_request",
            "title": suspended.summary or suspended.tool_name,
            "options": suspended.options,
            "tool_kind": suspended.tool_kind,
            "tool_name": suspended.tool_name,
        }
        if self._permission_adapter.is_hard_blocked(tool_call):
            # Denied in every mode, but still reported so the user sees why the tool failed.
            await self._emit_message({**event, "blocked": True}, True)
            return self._permission_adapter.cancelled_response()
        if self.permission_mode == "yolo":
            option_id = yolo_option_id(suspended.options)
            selected = self._permission_adapter.resolve_option_by_id(suspended.options, option_id)
            if selected is not None:
                return self._permission_adapter.selected_response(selected)
        await self._emit_message(event, True)

        entry = self._add_pending(suspended)
        try:
            return await entry.future
        finally:
            self._drop_pending(entry)

    async def session_update(self, session_id: str, update: Any, **_: Any) -> None:
        from acp.schema import (
            AgentMessageChunk,
            AgentThoughtChunk,
            ConfigOptionUpdate,
            CurrentModeUpdate,
            ToolCallProgress,
            ToolCallStart,
        )

        _session_id = session_id
        if isinstance(update, AgentMessageChunk):
            delta = self._take_delta("_assistant_text", update.content)
            if delta:
                await self._emit_message({"type": "text_delta", "text": delta}, False)
            return

        if isinstance(update, AgentThoughtChunk):
            delta = self._take_delta("_thought_text", update.content)
            if delta:
                await self._emit_message({"type": "reasoning_delta", "text": delta}, False)
            return

        if isinstance(update, ToolCallStart | ToolCallProgress):
            event = self._tool_event_from_state(update)
            if event is not None:
                await self._emit_message(event, True)
            return

        if isinstance(update, CurrentModeUpdate):
            self.current_mode_id = str(update.current_mode_id or "").strip() or self.current_mode_id
            return

        if isinstance(update, ConfigOptionUpdate):
            _config_id, current, _available = config_mode(update.config_options)
            self.current_mode_id = current or self.current_mode_id
            return

        # Plans, commands, usage and replayed user messages are not shown.

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        _ = params
        self._unsupported_method(method)

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        # A notification has no reply. ACP says to ignore the ones we do not know.
        _ = method, params

    def _unsupported_method(self, method: str) -> NoReturn:
        from acp import RequestError

        raise RequestError(code=-32601, message=f"Unsupported ACP extension method: {method}")

    async def finish_prompt(self) -> dict[str, Any] | None:
        if self._assistant_text:
            return {"type": "text", "text": self._assistant_text, "is_chunk": False}
        return None

    async def _emit_message(self, payload: dict[str, Any], is_last: bool) -> None:
        if self._on_message is None:
            return
        await self._on_message(payload, is_last)

    def _pending_entry(self, tool_call_id: str | None) -> _PendingPermission | None:
        key = (tool_call_id or "").strip()
        if key:
            return self._pending.get(key)
        for entry in self._pending.values():
            return entry
        return None

    def _add_pending(self, suspended: SuspendedPermission) -> _PendingPermission:
        key = suspended.tool_call_id
        if not key or key in self._pending:
            # No id, or the agent reused one: keep the requests apart anyway.
            self._permission_seq += 1
            key = f"{key or 'permission'}#{self._permission_seq}"
            suspended.tool_call_id = key
        entry = _PendingPermission(suspended, asyncio.get_running_loop().create_future())
        self._pending[key] = entry
        self._permission_requested.set()
        return entry

    def _drop_pending(self, entry: _PendingPermission) -> None:
        key = entry.suspended.tool_call_id
        if self._pending.get(key) is entry:
            del self._pending[key]
        if not self._pending:
            self._permission_requested.clear()

    def _settle(self, entry: _PendingPermission, response: Any) -> None:
        # Drop it now, not when the waiting handler wakes, so the next read of
        # ``pending_permission`` already sees the following request.
        self._drop_pending(entry)
        if not entry.future.done():
            entry.future.set_result(response)

    def _take_delta(self, attr: str, content: Any) -> str:
        """Append one ACP content chunk and return its text. Chunks are deltas."""
        text = self._extract_text_from_content(content)
        if not text:
            return ""
        setattr(self, attr, str(getattr(self, attr) or "") + text)
        return text

    def _extract_text_from_content(self, content: Any) -> str:
        if hasattr(content, "text") and isinstance(getattr(content, "text", None), str):
            return str(content.text)
        if isinstance(content, list):
            return "".join(part for part in (self._extract_text_from_content(item) for item in content) if part)
        if isinstance(content, dict) and content.get("type") == "text":
            return str(content.get("text") or "")
        return ""

    def _tool_event_from_state(self, update: Any) -> dict[str, Any] | None:
        from acp.schema import ToolCallStart

        call_id = str(getattr(update, "tool_call_id", "") or "")
        if not call_id:
            return None
        title = str(getattr(update, "title", None) or "unknown")
        kind = str(getattr(update, "kind", None) or "other")
        return {
            "type": "tool_start" if isinstance(update, ToolCallStart) else "tool_update",
            "name": title,
            "call_id": call_id,
            "title": title,
            "kind": kind,
            "detail": title,
            "status": str(getattr(update, "status", None) or ""),
            "output": _tool_output_text(update),
        }


def _tool_output_text(update: Any) -> str:
    """Text the tool already produced, short enough to show in the chat card."""
    parts: list[str] = []
    content = getattr(update, "content", None)
    if isinstance(content, list):
        for block in content:
            if isinstance(block, str) and block.strip():
                parts.append(block.strip())
                continue
            if isinstance(block, dict):
                text = block.get("text") or block.get("content")
            else:
                text = getattr(block, "text", None)
                if not isinstance(text, str):
                    inner = getattr(block, "content", None)
                    text = inner if isinstance(inner, str) else getattr(inner, "text", None)
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
    if not parts:
        raw = getattr(update, "raw_output", None)
        if isinstance(raw, str) and raw.strip():
            parts.append(raw.strip())
    text = "\n".join(parts).strip()
    if len(text) > 4000:
        return text[:4000]
    return text
