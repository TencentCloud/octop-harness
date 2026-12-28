"""Expose a :class:`~octop_harness.HarnessAgent` as an ACP agent over stdio."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from octop_harness._version import __version__
from octop_harness.acp._turn import (
    APPROVE_DECISION,
    ApprovalEvent,
    TextEvent,
    ToolEvent,
    TurnProjector,
    UsageEvent,
    action_can_be_approved,
    approval_actions,
    reject_decision,
    safe_error_text,
    session_cwd_problem,
    tool_kind,
    working_dir_problem,
)
from octop_harness.acp._turn import message_text as _message_text
from octop_harness.acp._turn import tool_output_text as _tool_output_text  # noqa: F401  (kept importable from here)
from octop_harness.acp.session_store import ACPSessionStore
from octop_harness.backends.utils import ASYNC_DEFENSIVE_OP_ERRORS

logger = logging.getLogger(__name__)

ACP_AGENT_META_KEY = "octop.agent"
ACP_EXPERT_CONFIG_ID = "expert"
ACP_EXPERT_CATEGORY = "_expert"

_ALLOW_OPTION_ID = "allow"
_REJECT_OPTION_ID = "reject"
_REJECTED_MESSAGE = "The user rejected this action in the ACP client."
_UNANSWERABLE_MESSAGE = "The ACP client cannot answer this request. Ask the user in plain text instead."

# Sync or async: hosts may finish embedding the agent after ACP initialize.
ExpertResolver = Callable[[str], Any | Awaitable[Any]]


def _reject_system_prompt(kwargs: dict[str, Any]) -> None:
    """Refuse a supplied system prompt. This agent does not advertise that capability."""
    if kwargs.get("system_prompt") is None and kwargs.get("systemPrompt") is None:
        return
    from acp import RequestError

    raise RequestError.invalid_params({"reason": "systemPrompt is not supported"})


@dataclass(frozen=True, slots=True)
class ACPExpertOption:
    """One selectable host expert advertised via ACP ``configOptions``."""

    value: str
    name: str
    description: str = ""


class _StreamTracker:
    """Per-turn state for converting harness chunks into ACP v1 updates."""

    def __init__(self) -> None:
        self.projector = TurnProjector()


def _extract_prompt_text(prompt: Any) -> str:
    parts: list[str] = []
    for block in prompt or []:
        text = block.get("text", "") if isinstance(block, dict) else getattr(block, "text", "")
        if text:
            parts.append(str(text))
    return "\n".join(parts)


def _event_to_update(event: TextEvent | ToolEvent) -> Any:
    from acp.schema import (
        AgentMessageChunk,
        AgentThoughtChunk,
        ContentToolCallContent,
        TextContentBlock,
        ToolCallProgress,
        ToolCallStart,
    )

    if isinstance(event, TextEvent):
        content = TextContentBlock(type="text", text=event.text)
        if event.thought:
            return AgentThoughtChunk(session_update="agent_thought_chunk", content=content)
        return AgentMessageChunk(session_update="agent_message_chunk", content=content)

    # Only fields that changed are set, so the client keeps the values it already has.
    fields: dict[str, Any] = {"tool_call_id": event.tool_call_id}
    if event.name:
        fields.update(title=event.name, name=event.name, kind=tool_kind(event.name))
    if event.status:
        # v1 has no "cancelled" tool status.
        fields["status"] = "failed" if event.status == "cancelled" else event.status
    if event.has_raw_input:
        fields["raw_input"] = event.raw_input
    if event.output is not None:
        fields["content"] = [
            ContentToolCallContent(type="content", content=TextContentBlock(type="text", text=event.output)),
        ]
    if event.first:
        fields.setdefault("title", "tool")
        return ToolCallStart(session_update="tool_call", **fields)
    return ToolCallProgress(session_update="tool_call_update", **fields)


def _chunk_to_updates(
    chunk: dict[str, Any],
    tracker: _StreamTracker,
    *,
    tool_name_buf: dict[str, str] | None = None,
    tool_id_buf: dict[str, str] | None = None,
) -> list[Any]:
    """Convert one harness chunk to v1 updates. The two buffers are kept for older callers."""
    _ = tool_name_buf, tool_id_buf
    return [
        _event_to_update(event) for event in tracker.projector.feed(chunk) if isinstance(event, TextEvent | ToolEvent)
    ]


class HarnessACPAgent:
    """ACP Agent implementation backed by one or more live harness agents.

    Single-harness mode (default): pass ``harness`` + optional ``agent_id``.

    Multi-expert mode: pass ``experts`` (selectable ACP ``configOptions``) and
    ``resolve_harness`` to resolve the live harness for the selected expert id.
    ``agent_id`` is the default ``currentValue`` (must be one of ``experts``).
    """

    def __init__(
        self,
        harness: Any | None = None,
        *,
        agent_id: str = "",
        experts: Sequence[ACPExpertOption] | None = None,
        resolve_harness: ExpertResolver | None = None,
        session_store: ACPSessionStore | None = None,
    ) -> None:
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
            self._experts = expert_list
            self._agent_id = default
            self._resolve_harness = resolve_harness
            self._harness = harness
        else:
            if harness is None:
                raise ValueError("harness is required when experts are not provided")
            self._experts = ()
            self._agent_id = agent_id
            self._resolve_harness = None
            self._harness = harness

        self._conn: Any = None
        self._sessions: dict[str, dict[str, Any]] = {}
        self._session_experts: dict[str, str] = {}
        self._store = session_store
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._active_turns: dict[str, tuple[Any, str]] = {}

    def on_connect(self, conn: Any) -> None:
        self._conn = conn

    def _session_expert_id(self, session_id: str) -> str:
        session = self._sessions.get(session_id) or {}
        return str(session.get("expert_id") or self._agent_id or "")

    def _thread_id_for_session(self, session_id: str, *, expert_id: str | None = None) -> str:
        """Map ACP session id to the harness checkpoint thread id."""
        eid = expert_id if expert_id is not None else self._session_expert_id(session_id)
        if self._experts and eid:
            return f"acp:{session_id}:{eid}"
        return session_id

    async def _bind_session(
        self,
        session_id: str,
        *,
        cwd: str,
        expert_id: str | None = None,
    ) -> str:
        """Register or refresh an active ACP session; return the bound expert id."""
        bound = expert_id or await self._bound_expert(session_id)
        self._sessions[session_id] = {"cwd": cwd, "expert_id": bound}
        if bound:
            self._session_experts[session_id] = bound
        await self._persist(session_id)
        return bound

    async def _bound_expert(self, session_id: str) -> str:
        """The expert a session id belongs to, before anything is recorded for it."""
        existing = self._sessions.get(session_id) or {}
        return str(
            existing.get("expert_id")
            or self._session_experts.get(session_id)
            or await self._stored_expert(session_id)
            or self._agent_id
            or (self._experts[0].value if self._experts else ""),
        )

    async def _stored_expert(self, session_id: str) -> str:
        """The expert an earlier process saved for this session, if it is still offered."""
        if self._store is None or not self._experts:
            return ""
        record = await self._store.aload(session_id) or {}
        expert_id = str(record.get("expertId") or "")
        return expert_id if expert_id in {item.value for item in self._experts} else ""

    async def _persist(self, session_id: str) -> None:
        session = self._sessions.get(session_id)
        if self._store is None or session is None:
            return
        cwd = str(session.get("cwd") or "")
        if not Path(cwd).is_absolute():
            return
        # Keep what a v2 connection stored for the same session (title, idempotency keys).
        record = await self._store.aload(session_id) or {}
        record.update(
            sessionId=session_id,
            cwd=cwd,
            expertId=str(session.get("expert_id") or ""),
            updatedAt=datetime.now(UTC).isoformat(),
        )
        await self._store.asave(session_id, record)

    async def _harness_for_session(self, session_id: str) -> Any:
        return await self._harness_for_expert(self._session_expert_id(session_id))

    async def _harness_for_expert(self, expert_id: str) -> Any:
        if self._resolve_harness is not None and expert_id:
            try:
                harness = self._resolve_harness(expert_id)
                if inspect.isawaitable(harness):
                    harness = await harness
                return harness
            except Exception as exc:
                from acp import RequestError

                raise RequestError.invalid_params(
                    {"configId": ACP_EXPERT_CONFIG_ID, "value": expert_id, "reason": str(exc)},
                ) from exc
        if self._harness is None:
            from acp import RequestError

            raise RequestError.internal_error({"reason": "no harness bound for ACP session"})
        return self._harness

    async def _require_usable_cwd(self, expert_id: str, cwd: str) -> None:
        """Refuse a session whose expert cannot work in ``cwd``, before anything is recorded."""
        from acp import RequestError

        reason = session_cwd_problem(cwd) or working_dir_problem(await self._harness_for_expert(expert_id), cwd)
        if reason is not None:
            raise RequestError.invalid_params({"cwd": cwd, "reason": reason})

    async def _replay_history(self, session_id: str) -> None:
        """Stream prior turns to the client (required by ACP ``session/load``)."""
        if self._conn is None:
            return
        from acp.schema import AgentMessageChunk, TextContentBlock, UserMessageChunk

        harness = await self._harness_for_session(session_id)
        aget_history = getattr(harness, "aget_history", None)
        if not callable(aget_history):
            return
        thread_id = self._thread_id_for_session(session_id)
        try:
            messages = await aget_history(thread_id, limit=None)
        except ASYNC_DEFENSIVE_OP_ERRORS:
            logger.exception("ACP load_session: history read failed session=%s", session_id)
            return

        for msg in messages or []:
            role = getattr(msg, "type", None) or getattr(msg, "role", None) or ""
            text = _message_text(getattr(msg, "content", None)).strip()
            if not text:
                continue
            role_s = str(role).lower()
            update: Any
            if role_s in {"human", "user"}:
                update = UserMessageChunk(
                    session_update="user_message_chunk",
                    content=TextContentBlock(type="text", text=text),
                )
            elif role_s in {"ai", "assistant"}:
                update = AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=TextContentBlock(type="text", text=text),
                )
            else:
                # Skip tool / system / unknown — load must still complete.
                continue
            await self._conn.session_update(session_id=session_id, update=update)

    def _expert_config_options(self, *, current_value: str) -> list[Any] | None:
        if not self._experts:
            return None
        from acp.schema import SessionConfigOptionSelect, SessionConfigSelectOption

        options = [
            SessionConfigSelectOption(
                value=item.value,
                name=item.name,
                description=item.description or None,
            )
            for item in self._experts
        ]
        return [
            SessionConfigOptionSelect(
                id=ACP_EXPERT_CONFIG_ID,
                name="Expert",
                description="Expert that handles this session",
                category=ACP_EXPERT_CATEGORY,
                type="select",
                current_value=current_value,
                options=options,
            ),
        ]

    def _session_meta(self, expert_id: str) -> dict[str, str] | None:
        return {ACP_AGENT_META_KEY: expert_id} if expert_id else None

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: Any | None = None,
        client_info: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        from acp import PROTOCOL_VERSION
        from acp.schema import (
            AgentCapabilities,
            Implementation,
            InitializeResponse,
            SessionCapabilities,
            SessionCloseCapabilities,
            SessionListCapabilities,
            SessionResumeCapabilities,
        )

        logger.info("ACP initialize: version=%s client=%s", protocol_version, client_info)
        negotiated = protocol_version if protocol_version == PROTOCOL_VERSION else PROTOCOL_VERSION
        return InitializeResponse(
            protocol_version=negotiated,
            agent_capabilities=AgentCapabilities(
                load_session=True,
                session_capabilities=SessionCapabilities(
                    close=SessionCloseCapabilities(),
                    resume=SessionResumeCapabilities(),
                    list=SessionListCapabilities(),
                ),
            ),
            agent_info=Implementation(
                name="octop",
                title="Octop Agent",
                version=__version__,
            ),
        )

    async def new_session(self, cwd: str, **kwargs: Any) -> Any:
        from acp.schema import NewSessionResponse

        _reject_system_prompt(kwargs)
        await self._require_usable_cwd(self._agent_id, cwd)
        session_id = uuid4().hex
        expert_id = await self._bind_session(session_id, cwd=cwd, expert_id=self._agent_id)
        logger.info("ACP new_session: id=%s cwd=%s expert=%s", session_id, cwd, expert_id)
        return NewSessionResponse(
            session_id=session_id,
            config_options=self._expert_config_options(current_value=expert_id),
            field_meta=self._session_meta(expert_id),
        )

    async def load_session(self, cwd: str, session_id: str, **kwargs: Any) -> Any:
        """Resume a prior conversation and replay history (ACP ``session/load``)."""
        from acp import RequestError
        from acp.schema import LoadSessionResponse

        token = str(session_id or "").strip()
        if not token:
            raise RequestError.invalid_params({"sessionId": session_id, "reason": "empty sessionId"})

        _reject_system_prompt(kwargs)
        await self._require_usable_cwd(await self._bound_expert(token), cwd)
        expert_id = await self._bind_session(token, cwd=cwd)
        logger.info("ACP load_session: id=%s cwd=%s expert=%s", token, cwd, expert_id)
        await self._replay_history(token)
        return LoadSessionResponse(
            config_options=self._expert_config_options(current_value=expert_id),
            field_meta=self._session_meta(expert_id),
        )

    async def resume_session(self, cwd: str, session_id: str, **kwargs: Any) -> Any:
        """Reconnect without replaying history (ACP ``session/resume``)."""
        from acp import RequestError
        from acp.schema import ResumeSessionResponse

        token = str(session_id or "").strip()
        if not token:
            raise RequestError.invalid_params({"sessionId": session_id, "reason": "empty sessionId"})

        _reject_system_prompt(kwargs)
        await self._require_usable_cwd(await self._bound_expert(token), cwd)
        expert_id = await self._bind_session(token, cwd=cwd)
        logger.info("ACP resume_session: id=%s cwd=%s expert=%s", token, cwd, expert_id)
        return ResumeSessionResponse(
            config_options=self._expert_config_options(current_value=expert_id),
            field_meta=self._session_meta(expert_id),
        )

    async def list_sessions(
        self,
        cursor: str | None = None,
        cwd: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """List active ACP sessions known to this process."""
        from acp.schema import ListSessionsResponse, SessionInfo

        _ = cursor
        sessions: list[Any] = []
        for sid, meta in self._sessions.items():
            session_cwd = str(meta.get("cwd") or "")
            if cwd and session_cwd and session_cwd != cwd:
                continue
            sessions.append(
                SessionInfo(
                    session_id=sid,
                    cwd=session_cwd or (cwd or "/"),
                    field_meta=self._session_meta(str(meta.get("expert_id") or "")),
                ),
            )
        return ListSessionsResponse(sessions=sessions, next_cursor=None)

    async def set_config_option(
        self,
        config_id: str,
        session_id: str,
        value: str | bool,
        **kwargs: Any,
    ) -> Any:
        from acp import RequestError
        from acp.schema import SetSessionConfigOptionResponse

        if not self._experts:
            raise RequestError.invalid_params({"configId": config_id, "reason": "no config options"})
        if config_id != ACP_EXPERT_CONFIG_ID:
            raise RequestError.invalid_params({"configId": config_id, "reason": "unknown configId"})
        if not isinstance(value, str):
            raise RequestError.invalid_params(
                {"configId": config_id, "reason": "expert value must be a string id"},
            )
        allowed = {item.value for item in self._experts}
        if value not in allowed:
            raise RequestError.invalid_params(
                {"configId": config_id, "value": value, "reason": "value not in options"},
            )

        session = self._sessions.get(session_id)
        if session is None:
            raise RequestError.invalid_params(
                {"sessionId": session_id, "reason": "unknown session"},
            )
        if session_id in self._active_turns:
            raise RequestError.invalid_params(
                {"sessionId": session_id, "reason": "cannot switch expert during an active turn"},
            )

        # Also starts the expert when the host resolves lazily.
        await self._require_usable_cwd(value, str(session.get("cwd") or ""))

        session["expert_id"] = value
        self._session_experts[session_id] = value
        await self._persist(session_id)
        logger.info("ACP set_config_option: session=%s expert=%s", session_id, value)
        options = self._expert_config_options(current_value=value)
        assert options is not None
        return SetSessionConfigOptionResponse(config_options=options)

    async def prompt(self, prompt: Any, session_id: str, **kwargs: Any) -> Any:
        from acp import RequestError
        from acp.schema import PromptResponse

        text = _extract_prompt_text(prompt)
        if not text:
            return PromptResponse(stop_reason="end_turn")

        if session_id not in self._sessions:
            raise RequestError.invalid_params(
                {"sessionId": session_id, "reason": "unknown session"},
            )

        expert_id = self._session_expert_id(session_id)
        harness = await self._harness_for_session(session_id)

        cancel_event = asyncio.Event()
        self._cancel_events[session_id] = cancel_event
        thread_id = self._thread_id_for_session(session_id, expert_id=expert_id)
        self._active_turns[session_id] = (harness, thread_id)
        projector = TurnProjector()

        request: dict[str, Any] = {
            "messages": [{"role": "user", "content": text}],
            "thread_id": thread_id,
            "source": "acp",
        }
        if expert_id:
            request["agent_id"] = expert_id
        cwd = str(self._sessions[session_id].get("cwd") or "")
        if cwd:
            # The expert works in the client's project for this turn.
            request["working_dir"] = cwd

        cancelled = False
        final_status = "completed"
        try:
            cancelled = await self._run_streams(harness, request, session_id, projector, cancel_event)
        except RequestError:
            final_status = "failed"
            raise
        except Exception as exc:
            if cancel_event.is_set():
                cancelled = True
            else:
                # v1 reports a failed turn as an error response, not as reply text with "end_turn".
                final_status = "failed"
                logger.exception("ACP prompt error: session=%s", session_id)
                raise RequestError.internal_error({"reason": safe_error_text(exc)}) from exc
        finally:
            self._cancel_events.pop(session_id, None)
            self._active_turns.pop(session_id, None)
            with contextlib.suppress(Exception):
                for event in projector.finish("cancelled" if cancelled else final_status):
                    if isinstance(event, TextEvent | ToolEvent):
                        await self._send(session_id, event)
        return PromptResponse(stop_reason="cancelled" if cancelled else "end_turn")

    async def _run_streams(
        self,
        harness: Any,
        request: dict[str, Any],
        session_id: str,
        projector: TurnProjector,
        cancel_event: asyncio.Event,
    ) -> bool:
        """Run the turn, pausing whenever the agent asks for approval. True when it was cancelled."""
        stream = harness.stream(request)
        while True:
            approval = await self._stream_prompt(
                stream,
                session_id=session_id,
                cancel_event=cancel_event,
                projector=projector,
            )
            if cancel_event.is_set():
                return True
            if approval is None:
                return False
            decisions = await self._decide(session_id, projector, approval, cancel_event)
            if decisions is None:
                return True
            resume = getattr(harness, "resume_hitl", None)
            if not callable(resume):
                raise RuntimeError("this agent cannot continue after an approval request")
            stream = resume(request["thread_id"], decisions)

    async def _send(self, session_id: str, event: TextEvent | ToolEvent) -> None:
        if self._conn is not None:
            await self._conn.session_update(session_id=session_id, update=_event_to_update(event))

    async def _stream_prompt(
        self,
        stream: Any,
        *,
        session_id: str,
        cancel_event: asyncio.Event,
        projector: TurnProjector,
    ) -> ApprovalEvent | None:
        """Forward one harness stream; return the approval request it stopped on, if any."""
        approval: ApprovalEvent | None = None
        try:
            async for chunk in stream:
                if cancel_event.is_set():
                    logger.info("ACP prompt cancelled: session=%s", session_id)
                    break
                for event in projector.feed(chunk):
                    if isinstance(event, UsageEvent):
                        continue
                    if isinstance(event, ApprovalEvent):
                        approval = event
                        continue
                    if not isinstance(event, TextEvent | ToolEvent):
                        continue
                    if cancel_event.is_set():
                        break
                    await self._send(session_id, event)
        finally:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except ASYNC_DEFENSIVE_OP_ERRORS:
                    logger.debug("ACP: stream aclose failed for session=%s", session_id, exc_info=True)
        return approval

    async def _decide(
        self,
        session_id: str,
        projector: TurnProjector,
        approval: ApprovalEvent,
        cancel_event: asyncio.Event,
    ) -> list[dict[str, Any]] | None:
        """Ask the client about each paused action. ``None`` means the turn was cancelled."""
        actions = approval_actions(approval.request)
        if not actions:
            raise RuntimeError("the agent paused for input that ACP cannot relay")
        decisions: list[dict[str, Any]] = []
        for action in actions:
            name = str(action.get("name") or "tool")
            if not action_can_be_approved(approval.request, name):
                decisions.append(reject_decision(_UNANSWERABLE_MESSAGE))
                await self._end_tool(session_id, projector, projector.claim_open_tool(name))
                continue
            tool_id = projector.claim_open_tool(name)
            if tool_id is None:
                announced = projector.announce(name, action["args"]) if "args" in action else projector.announce(name)
                tool_id = announced.tool_call_id
                await self._send(session_id, announced)
            approved = await self._ask_permission(session_id, tool_id, action, cancel_event)
            if approved is None:
                return None
            if not approved:
                await self._end_tool(session_id, projector, tool_id)
            decisions.append(APPROVE_DECISION if approved else reject_decision(_REJECTED_MESSAGE))
        return decisions

    async def _end_tool(self, session_id: str, projector: TurnProjector, tool_id: str | None) -> None:
        """A tool call the user did not approve is closed, not left pending."""
        event = projector.close_tool(tool_id, "cancelled") if tool_id else None
        if event is not None:
            await self._send(session_id, event)

    async def _ask_permission(
        self,
        session_id: str,
        tool_id: str,
        action: dict[str, Any],
        cancel_event: asyncio.Event,
    ) -> bool | None:
        from acp.schema import PermissionOption, ToolCallUpdate

        name = str(action.get("name") or "tool")
        if self._conn is None:
            # Nobody can answer, and an unanswered request is never an approval.
            return False

        fields: dict[str, Any] = {"tool_call_id": tool_id, "title": name, "name": name, "kind": tool_kind(name)}
        if action.get("args") is not None:
            fields["raw_input"] = action["args"]
        ask = asyncio.ensure_future(
            self._conn.request_permission(
                session_id=session_id,
                tool_call=ToolCallUpdate(**fields),
                options=[
                    PermissionOption(option_id=_ALLOW_OPTION_ID, name="Allow", kind="allow_once"),
                    PermissionOption(option_id=_REJECT_OPTION_ID, name="Reject", kind="reject_once"),
                ],
            ),
        )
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
            logger.warning("ACP: permission request failed for session=%s", session_id, exc_info=True)
            return False
        outcome = getattr(response, "outcome", None)
        return getattr(outcome, "outcome", "") == "selected" and getattr(outcome, "option_id", "") == _ALLOW_OPTION_ID

    async def close_session(self, session_id: str, **kwargs: Any) -> Any:
        from acp.schema import CloseSessionResponse

        logger.info("ACP close_session: session=%s", session_id)
        self._signal_cancel(session_id)
        self._sessions.pop(session_id, None)
        return CloseSessionResponse()

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        logger.info("ACP cancel: session=%s", session_id)
        self._signal_cancel(session_id)

    def _signal_cancel(self, session_id: str) -> None:
        event = self._cancel_events.get(session_id)
        if event is not None:
            event.set()
        active = self._active_turns.get(session_id)
        if active is None:
            return
        harness, thread_id = active
        cancel = getattr(harness, "cancel", None)
        if callable(cancel):
            try:
                cancel(thread_id)
            except ASYNC_DEFENSIVE_OP_ERRORS:
                logger.debug("ACP: harness cancel failed for session=%s", session_id, exc_info=True)


def _acp_agent_cls(
    harness: Any | None,
    *,
    agent_id: str = "",
    experts: Sequence[ACPExpertOption] | None = None,
    resolve_harness: ExpertResolver | None = None,
    session_store: ACPSessionStore | None = None,
) -> type:
    """Concrete ACP agent class with implementation-first MRO.

    ``acp.Agent`` is a :class:`~typing.Protocol`. Putting it *before*
    :class:`HarnessACPAgent` makes Protocol stub methods (returning
    ``None``) win lookup, so ``initialize`` / ``session/new`` serialize
    as JSON ``null`` and IDE clients (Zed, Multica, …) fail to handshake.
    Implementation must come first: ``(HarnessACPAgent, Agent)``.
    """
    from acp import Agent

    class _Agent(HarnessACPAgent, Agent):  # type: ignore[misc]
        def __init__(self) -> None:
            HarnessACPAgent.__init__(
                self,
                harness,
                agent_id=agent_id,
                experts=experts,
                resolve_harness=resolve_harness,
                session_store=session_store,
            )

    return _Agent


async def run_harness_acp_server(
    harness: Any | None = None,
    *,
    agent_id: str = "",
    experts: Sequence[ACPExpertOption] | Mapping[str, Mapping[str, str]] | None = None,
    resolve_harness: ExpertResolver | None = None,
    session_store_dir: str | Path | None = None,
) -> None:
    """Run as an ACP agent on stdio until the client disconnects.

    Serves protocol v1 and v2 on the same connection. The client chooses the
    version in ``initialize``; v2 is selected when the request asks for it.

    ``session_store_dir`` is where session records are kept so a later process
    can list and resume them. Without it, sessions last as long as this process.
    """
    from acp.experimental.negotiation import AgentProtocolRouter

    coerced = _coerce_experts(experts)
    store = ACPSessionStore(session_store_dir) if session_store_dir is not None else None

    def _v1_factory(_conn: Any) -> Any:
        return _acp_agent_cls(
            harness,
            agent_id=agent_id,
            experts=coerced,
            resolve_harness=resolve_harness,
            session_store=store,
        )()

    def _v2_factory(_conn: Any) -> Any:
        from octop_harness.acp.server_v2 import build_harness_acp_v2_agent

        return build_harness_acp_v2_agent(
            harness,
            agent_id=agent_id,
            experts=coerced,
            resolve_harness=resolve_harness,
            session_store=store,
        )

    from acp._transport import NdjsonTransport
    from acp.stdio import _owned_stdio_streams
    from acp.task import MessageSender

    from octop_harness.acp.request_ids import RejectInvalidRequestIds, RejectRepeatedInitialize

    # Same stdio owner ``AgentProtocolRouter.run()`` uses, so blocking modes are restored.
    async with _owned_stdio_streams(50 * 1024 * 1024) as (reader, writer):
        transport = RejectRepeatedInitialize(
            RejectInvalidRequestIds(
                NdjsonTransport(reader, MessageSender(writer), reject_batches=True),
            )
        )
        await AgentProtocolRouter(v1=_v1_factory, v2=_v2_factory).run(transport)


def build_harness_acp_agent(
    harness: Any | None = None,
    *,
    agent_id: str = "",
    experts: Sequence[ACPExpertOption] | Mapping[str, Mapping[str, str]] | None = None,
    resolve_harness: ExpertResolver | None = None,
    session_store: ACPSessionStore | None = None,
) -> Any:
    """Build an ACP :class:`acp.Agent` wrapper around a harness (for tests)."""
    return _acp_agent_cls(
        harness,
        agent_id=agent_id,
        experts=_coerce_experts(experts),
        resolve_harness=resolve_harness,
        session_store=session_store,
    )()


def _coerce_experts(
    experts: Sequence[ACPExpertOption] | Mapping[str, Mapping[str, str]] | None,
) -> tuple[ACPExpertOption, ...] | None:
    if experts is None:
        return None
    if isinstance(experts, Mapping):
        return tuple(
            ACPExpertOption(
                value=key,
                name=str(meta.get("name") or key),
                description=str(meta.get("description") or ""),
            )
            for key, meta in experts.items()
        )
    return tuple(experts)
