"""ACP protocol v2 agent backed by one or more live harness agents."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from octop_harness._version import __version__
from octop_harness.acp._turn import (
    APPROVE_DECISION,
    ApprovalEvent,
    CompactionEvent,
    SubagentEvent,
    TextEvent,
    TextRunEnd,
    ToolEvent,
    TurnProjector,
    UsageEvent,
    action_can_be_approved,
    approval_actions,
    message_text,
    reject_decision,
    safe_error_text,
    tool_kind,
    working_dir_problem,
)
from octop_harness.acp.server import (
    ACP_EXPERT_CATEGORY,
    ACP_EXPERT_CONFIG_ID,
    ACPExpertOption,
)
from octop_harness.acp.session_store import ACPSessionStore
from octop_harness.backends.utils import ASYNC_DEFENSIVE_OP_ERRORS

logger = logging.getLogger(__name__)

ExpertResolver = Callable[[str], Any | Awaitable[Any]]

# v2 reserves unprefixed ``_meta`` keys, so the extension key carries a reverse-DNS prefix.
ACP_V2_AGENT_META_KEY = "com.tencent.octop/agent"

_BASELINE_PROMPT_TYPES = frozenset({"text", "resource_link"})
_ALLOW_OPTION_ID = "allow"
_REJECT_OPTION_ID = "reject"
_REJECTED_MESSAGE = "The user rejected this action in the ACP client."
_UNANSWERABLE_MESSAGE = "The ACP client cannot answer this request. Ask the user in plain text instead."
_TITLE_LIMIT = 80


@dataclass
class _IdempotentPrompt:
    message_id: str
    fingerprint: str
    future: asyncio.Future[str] | None = None


@dataclass
class _HeldPrompt:
    fingerprint: str
    blocks: list[Any]
    text: str
    idempotency_key: str | None
    future: asyncio.Future[str]


@dataclass
class _V2Session:
    cwd: str
    expert_id: str
    active: bool = True
    closing: bool = False
    state: str = "idle"
    stop_reason: str | None = None
    title: str = ""
    updated_at: datetime | None = None
    # A session restored from disk reads its conversation from the harness on first replay.
    needs_history: bool = False
    transcript: list[dict[str, Any]] = field(default_factory=list)
    idempotency: dict[str, _IdempotentPrompt] = field(default_factory=dict)
    cancel_event: asyncio.Event | None = None
    turn_task: asyncio.Task[None] | None = None
    held: list[_HeldPrompt] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    replaying: bool = False
    held_updates: list[Any] = field(default_factory=list)
    turn_expert_id: str = ""
    turn_harness: Any = None
    turn_thread_id: str = ""
    # tool_call_id -> child session id for `task` calls in this session
    subagents: dict[str, str] = field(default_factory=dict)
    compactions: int = 0


def _not_found(session_id: str) -> Any:
    from acp.exceptions import RequestError

    return RequestError(-32002, "Resource not found", {"sessionId": session_id})


def _require_absolute_cwd(cwd: str) -> str:
    from acp.exceptions import RequestError

    if not cwd or not Path(cwd).is_absolute():
        raise RequestError.invalid_params({"cwd": cwd, "reason": "cwd must be an absolute path"})
    return cwd


def _reject_system_prompt(kwargs: dict[str, Any]) -> None:
    """Refuse a supplied system prompt. This agent does not advertise that capability."""
    from acp.exceptions import RequestError

    if kwargs.get("system_prompt") is None and kwargs.get("systemPrompt") is None:
        return
    raise RequestError.invalid_params({"reason": "systemPrompt is not supported"})


def _block_type(block: Any) -> str:
    if isinstance(block, dict):
        return str(block.get("type") or "")
    return str(getattr(block, "type", "") or "")


def _block_text(block: Any) -> str:
    if isinstance(block, dict):
        return str(block.get("text") or "")
    return str(getattr(block, "text", "") or "")


def _block_field(block: Any, name: str) -> str:
    value = block.get(name) if isinstance(block, dict) else getattr(block, name, None)
    return "" if value is None else str(value)


def _prompt_fingerprint(prompt: Sequence[Any]) -> str:
    dumped: list[Any] = []
    for block in prompt:
        if hasattr(block, "model_dump"):
            dumped.append(block.model_dump(mode="json", by_alias=True, exclude_none=True))
        elif isinstance(block, dict):
            dumped.append(block)
        else:
            dumped.append({"type": _block_type(block), "text": _block_text(block)})
    return json.dumps(dumped, sort_keys=True, default=str)


def _prompt_text(prompt: Sequence[Any]) -> str:
    parts: list[str] = []
    for block in prompt:
        kind = _block_type(block)
        if kind == "text":
            text = _block_text(block)
            if text:
                parts.append(text)
        elif kind == "resource_link":
            name = _block_field(block, "name") or "resource"
            uri = _block_field(block, "uri")
            parts.append(f"{name}: {uri}" if uri else name)
    return "\n".join(parts)


def _content_blocks(prompt: Sequence[Any]) -> list[Any]:
    from acp.experimental.v2 import schema

    blocks: list[Any] = []
    for block in prompt:
        kind = _block_type(block)
        if kind == "text":
            blocks.append(schema.TextContentBlock(type="text", text=_block_text(block)))
        elif kind == "resource_link":
            blocks.append(
                schema.ResourceContentBlock(
                    type="resource_link",
                    name=_block_field(block, "name") or "resource",
                    uri=_block_field(block, "uri"),  # type: ignore[arg-type]
                    title=_block_field(block, "title") or None,
                    description=_block_field(block, "description") or None,
                    mime_type=_block_field(block, "mimeType") or _block_field(block, "mime_type") or None,
                ),
            )
    return blocks


def _title_from(text: str) -> str:
    line = next((part.strip() for part in text.splitlines() if part.strip()), "")
    return line if len(line) <= _TITLE_LIMIT else line[: _TITLE_LIMIT - 1] + "…"


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _validate_mcp_servers(servers: Any) -> None:
    """Reject MCP servers: this agent advertises no MCP transport for sessions."""
    from acp.exceptions import RequestError

    names: set[str] = set()
    unsupported = ""
    for server in servers or []:
        name = _block_field(server, "name")
        kind = _block_type(server) or "stdio"
        if name in names:
            raise RequestError.invalid_params({"mcpServers": name, "reason": "duplicate MCP server name"})
        names.add(name)
        if kind == "stdio" and not Path(_block_field(server, "command")).is_absolute():
            raise RequestError.invalid_params(
                {"mcpServers": name, "reason": "stdio MCP server command must be an absolute path"},
            )
        unsupported = unsupported or kind
    if unsupported:
        raise RequestError.invalid_params(
            {"mcpServers": unsupported, "reason": "MCP server transport is not supported by this agent"},
        )


class HarnessACPV2Agent:
    """ACP v2 agent. Multi-expert selection stays a session config option."""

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
        self._sessions: dict[str, _V2Session] = {}
        self._store = session_store
        self._background: set[asyncio.Task[None]] = set()

    def on_connect(self, conn: Any) -> None:
        self._conn = conn

    def _session_meta(self, expert_id: str) -> dict[str, str] | None:
        return {ACP_V2_AGENT_META_KEY: expert_id} if expert_id else None

    def _expert_config_options(self, *, current_value: str) -> list[Any] | None:
        if not self._experts:
            return None
        from acp.experimental.v2 import schema

        return [
            schema.SelectSessionConfigOption(
                config_id=ACP_EXPERT_CONFIG_ID,
                name="Expert",
                description="Expert that handles this session",
                category=ACP_EXPERT_CATEGORY,
                type="select",
                current_value=current_value,
                options=[
                    schema.SessionConfigSelectOption(
                        value=item.value,
                        name=item.name,
                        description=item.description or None,
                    )
                    for item in self._experts
                ],
            ),
        ]

    def _thread_id(self, session_id: str, expert_id: str) -> str:
        if self._experts and expert_id:
            return f"acp:{session_id}:{expert_id}"
        return session_id

    async def _require_session(self, session_id: str, *, active: bool) -> _V2Session:
        session = self._sessions.get(session_id) if active else await self._lookup(session_id)
        if session is None or (active and not session.active):
            raise _not_found(session_id)
        return session

    async def _lookup(self, session_id: str) -> _V2Session | None:
        """Find a session in memory, or restore the record an earlier process saved."""
        session = self._sessions.get(session_id)
        if session is not None or self._store is None:
            return session
        record = await self._store.aload(session_id)
        if record is None:
            return None
        expert_id = str(record.get("expertId") or "")
        if not self._experts or expert_id not in {item.value for item in self._experts}:
            expert_id = self._agent_id
        session = _V2Session(
            cwd=str(record.get("cwd") or ""),
            expert_id=expert_id,
            active=False,
            title=str(record.get("title") or ""),
            updated_at=_parse_time(record.get("updatedAt")),
            needs_history=True,
        )
        keys = record.get("keys")
        if isinstance(keys, dict):
            for key, entry in keys.items():
                if isinstance(entry, dict) and entry.get("messageId"):
                    session.idempotency[str(key)] = _IdempotentPrompt(
                        message_id=str(entry["messageId"]),
                        fingerprint=str(entry.get("fingerprint") or ""),
                    )
        self._sessions[session_id] = session
        return session

    async def _persist(self, session_id: str, session: _V2Session) -> None:
        if self._store is None:
            return
        keys = {
            key: {"messageId": item.message_id, "fingerprint": item.fingerprint}
            for key, item in session.idempotency.items()
            if item.message_id
        }
        await self._store.asave(
            session_id,
            {
                "sessionId": session_id,
                "cwd": session.cwd,
                "expertId": session.expert_id,
                "title": session.title,
                "updatedAt": session.updated_at.isoformat() if session.updated_at else None,
                "keys": keys,
            },
        )

    async def _resolve(self, expert_id: str) -> Any:
        from acp.exceptions import RequestError

        if self._resolve_harness is not None and expert_id:
            try:
                harness = self._resolve_harness(expert_id)
                if inspect.isawaitable(harness):
                    harness = await harness
                return harness
            except Exception as exc:
                raise RequestError.internal_error(
                    {"configId": ACP_EXPERT_CONFIG_ID, "value": expert_id, "reason": safe_error_text(exc)},
                ) from exc
        if self._harness is None:
            raise RequestError.internal_error({"reason": "no harness bound for ACP session"})
        return self._harness

    async def _require_usable_cwd(self, expert_id: str, cwd: str) -> Any:
        """Return the expert's harness, refusing a ``cwd`` the expert cannot work in."""
        from acp.exceptions import RequestError

        harness = await self._resolve(expert_id)
        reason = working_dir_problem(harness, cwd)
        if reason is not None:
            raise RequestError.invalid_params({"cwd": cwd, "reason": reason})
        return harness

    async def _emit(self, session_id: str, update: Any) -> None:
        session = self._sessions.get(session_id)
        if session is None or self._conn is None:
            return
        if session.replaying:
            session.held_updates.append(update)
            return
        if not session.active:
            return
        await self._conn.session_update(session_id=session_id, update=update)

    async def _emit_state(
        self,
        session_id: str,
        *,
        state: str,
        stop_reason: str | None = None,
        failure: BaseException | None = None,
    ) -> None:
        from acp.experimental.v2 import schema

        session = self._sessions.get(session_id)
        if session is not None:
            session.state = state
            if state == "idle":
                session.stop_reason = stop_reason
        update: Any
        if state == "running":
            update = schema.RunningSessionStateUpdate()
        elif state == "requires_action":
            update = schema.RequiresActionSessionStateUpdate()
        else:
            fields: dict[str, Any] = {}
            if stop_reason:
                fields["stop_reason"] = stop_reason
            if failure is not None:
                fields["error"] = schema.Error(code=-32603, message=safe_error_text(failure))
            update = schema.IdleSessionStateUpdate(**fields)
        await self._emit(session_id, update)

    async def initialize(
        self,
        protocol_version: int,
        info: Any,
        capabilities: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        from acp.exceptions import RequestError
        from acp.experimental.v2 import PROTOCOL_VERSION, schema

        _ = capabilities, kwargs, info
        logger.info("ACP v2 initialize: version=%s", protocol_version)
        if protocol_version < PROTOCOL_VERSION:
            raise RequestError.unsupported_protocol_version(protocol_version, [PROTOCOL_VERSION])
        return schema.InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            info=schema.Implementation(name="octop", title="Octop Agent", version=__version__),
            capabilities=schema.AgentCapabilities(session=schema.SessionCapabilities()),
            auth_methods=[],
        )

    async def new_session(self, cwd: str, **kwargs: Any) -> Any:
        from acp.experimental.v2 import schema

        cwd = _require_absolute_cwd(cwd)
        _reject_system_prompt(kwargs)
        _validate_mcp_servers(kwargs.get("mcp_servers"))
        session_id = uuid4().hex
        expert_id = self._agent_id or (self._experts[0].value if self._experts else "")
        await self._require_usable_cwd(expert_id, cwd)
        session = _V2Session(cwd=cwd, expert_id=expert_id, updated_at=datetime.now(UTC))
        self._sessions[session_id] = session
        await self._persist(session_id, session)
        logger.info("ACP v2 new_session: id=%s cwd=%s expert=%s", session_id, cwd, expert_id)
        return schema.NewSessionResponse(
            session_id=session_id,
            config_options=self._expert_config_options(current_value=expert_id),
            available_commands=[],
            field_meta=self._session_meta(expert_id),
        )

    async def list_sessions(
        self,
        cwd: str | None = None,
        cursor: str | None = None,
        **kwargs: Any,
    ) -> Any:
        from acp.exceptions import RequestError
        from acp.experimental.v2 import schema

        _ = kwargs
        # This agent returns one page, so it never hands out a cursor to send back.
        if cursor is not None:
            raise RequestError.invalid_params({"cursor": cursor, "reason": "unknown cursor"})
        if cwd is not None:
            _require_absolute_cwd(cwd)
        entries: dict[str, tuple[str, str, str, datetime | None]] = {
            session_id: (session.cwd, session.expert_id, session.title, session.updated_at)
            for session_id, session in self._sessions.items()
        }
        if self._store is not None:
            for record in await self._store.arecords():
                session_id = str(record.get("sessionId") or "")
                if session_id and session_id not in entries:
                    entries[session_id] = (
                        str(record.get("cwd") or ""),
                        str(record.get("expertId") or ""),
                        str(record.get("title") or ""),
                        _parse_time(record.get("updatedAt")),
                    )
        oldest = datetime.min.replace(tzinfo=UTC)
        ordered = sorted(entries.items(), key=lambda item: item[1][3] or oldest, reverse=True)
        sessions: list[Any] = []
        for session_id, (session_cwd, expert_id, title, updated_at) in ordered:
            if (cwd and session_cwd != cwd) or not session_cwd:
                continue
            fields: dict[str, Any] = {"session_id": session_id, "cwd": session_cwd}
            if title:
                fields["title"] = title
            if updated_at is not None:
                fields["updated_at"] = updated_at
            meta = self._session_meta(expert_id)
            if meta:
                fields["field_meta"] = meta
            sessions.append(schema.SessionInfo(**fields))
        return schema.ListSessionsResponse(sessions=sessions, next_cursor=None)

    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        replay_from: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        from acp.exceptions import RequestError
        from acp.experimental.v2 import schema

        cwd = _require_absolute_cwd(cwd)
        _reject_system_prompt(kwargs)
        _validate_mcp_servers(kwargs.get("mcp_servers"))
        session = await self._require_session(session_id, active=False)
        replay_type = _replay_type(replay_from)
        if replay_type not in {None, "start"}:
            raise RequestError.invalid_params({"replayFrom": replay_type, "reason": "unsupported replay cursor"})
        await self._require_usable_cwd(session.expert_id, cwd)

        async with session.lock:
            if session.replaying:
                raise RequestError.invalid_request({"sessionId": session_id, "reason": "replay already in progress"})
            previous_cwd = session.cwd
            session.cwd = cwd
            session.replaying = replay_type == "start"
            session.held_updates = []
            try:
                if replay_type == "start":
                    await self._replay(session_id, session)
                    await self._send_now(session_id, schema.SessionReplayComplete())
                    held = session.held_updates
                    session.held_updates = []
                    session.replaying = False
                    for update in held:
                        if getattr(update, "session_update", "") == "state_update":
                            continue
                        await self._send_now(session_id, update)
                await self._send_state_snapshot(session_id, session)
                await self._send_session_info(session_id, session)
            except BaseException:
                session.cwd = previous_cwd
                held = session.held_updates
                session.replaying = False
                session.held_updates = []
                if session.active and held:
                    # Live updates held during the failed replay still belong to the active session.
                    self._spawn(self._flush_after_error(session_id, held))
                raise
            session.active = True
            session.closing = False
            await self._persist(session_id, session)
        return schema.ResumeSessionResponse(
            config_options=self._expert_config_options(current_value=session.expert_id),
            available_commands=[],
            field_meta=self._session_meta(session.expert_id),
        )

    def _spawn(self, coro: Any) -> None:
        task = asyncio.get_running_loop().create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _flush_after_error(self, session_id: str, held: list[Any]) -> None:
        # Yield first so the error response to the failed resume is written before these.
        await asyncio.sleep(0)
        for update in held:
            with contextlib.suppress(Exception):
                await self._send_now(session_id, update)

    async def _send_now(self, session_id: str, update: Any) -> None:
        if self._conn is None:
            return
        await self._conn.session_update(session_id=session_id, update=update)

    async def _send_state_snapshot(self, session_id: str, session: _V2Session) -> None:
        from acp.experimental.v2 import schema

        if session.state == "running":
            await self._send_now(session_id, schema.RunningSessionStateUpdate())
            return
        if session.state == "requires_action":
            await self._send_now(session_id, schema.RequiresActionSessionStateUpdate())
            return
        fields: dict[str, Any] = {"stop_reason": session.stop_reason} if session.stop_reason else {}
        await self._send_now(session_id, schema.IdleSessionStateUpdate(**fields))

    async def _send_session_info(self, session_id: str, session: _V2Session) -> None:
        from acp.experimental.v2 import schema

        fields: dict[str, Any] = {}
        if session.title:
            fields["title"] = session.title
        if session.updated_at is not None:
            fields["updated_at"] = session.updated_at
        await self._send_now(session_id, schema.SessionInfoUpdate(**fields))

    async def _replay(self, session_id: str, session: _V2Session) -> None:
        if session.needs_history or not session.transcript:
            await self._load_history(session_id, session)
            session.needs_history = False
        for item in list(session.transcript):
            await self._send_now(session_id, _transcript_update(item))

    async def _load_history(self, session_id: str, session: _V2Session) -> None:
        from acp.exceptions import RequestError
        from acp.experimental.v2 import schema

        harness = await self._resolve(session.expert_id)
        aget_history = getattr(harness, "aget_history", None)
        if not callable(aget_history):
            return
        thread_id = self._thread_id(session_id, session.expert_id)
        try:
            messages = await aget_history(thread_id, limit=None)
        except ASYNC_DEFENSIVE_OP_ERRORS as exc:
            raise RequestError.internal_error({"sessionId": session_id, "reason": "history read failed"}) from exc
        transcript: list[dict[str, Any]] = []
        tools: dict[str, dict[str, Any]] = {}
        for index, msg in enumerate(messages or []):
            role = str(getattr(msg, "type", None) or getattr(msg, "role", None) or "").lower()
            text = message_text(getattr(msg, "content", None)).strip()
            # The stored id is the one the prompt response returned, so replay reuses it.
            message_id = str(getattr(msg, "id", None) or f"hist_{index}")
            if role in {"human", "user"} and text:
                transcript.append(
                    {
                        "kind": "user",
                        "message_id": message_id,
                        "content": [schema.TextContentBlock(type="text", text=text)],
                    },
                )
            elif role in {"ai", "assistant"}:
                if text:
                    transcript.append({"kind": "agent", "message_id": message_id, "content": text})
                for call in getattr(msg, "tool_calls", None) or []:
                    if not isinstance(call, dict) or not call.get("id"):
                        continue
                    entry = _tool_entry(str(call["id"]), str(call.get("name") or "tool"))
                    entry["status"] = "completed"
                    if call.get("args") is not None:
                        entry["raw_input"] = call["args"]
                    tools[entry["tool_call_id"]] = entry
                    transcript.append(entry)
            elif role == "tool":
                tool_id = str(getattr(msg, "tool_call_id", None) or f"hist_tool_{index}")
                known = tools.get(tool_id)
                if known is None:
                    known = _tool_entry(tool_id, str(getattr(msg, "name", None) or "tool"))
                    transcript.append(known)
                entry = known
                failed = str(getattr(msg, "status", "") or "").lower() == "error"
                entry["status"] = "failed" if failed else "completed"
                entry["output"] = text or "(no output)"
        session.transcript = transcript

    async def set_config_option(
        self,
        config_id: str,
        session_id: str,
        value: Any,
        *,
        type: str | None = None,
        **kwargs: Any,
    ) -> Any:
        from acp.exceptions import RequestError
        from acp.experimental.v2 import schema

        _ = kwargs
        session = await self._require_session(session_id, active=True)
        if not self._experts:
            raise RequestError.invalid_params({"configId": config_id, "reason": "no config options"})
        if config_id != ACP_EXPERT_CONFIG_ID:
            raise RequestError.invalid_params({"configId": config_id, "reason": "unknown configId"})
        if type not in {None, "id"}:
            raise RequestError.invalid_params({"configId": config_id, "type": type, "reason": "expected type id"})
        if not isinstance(value, str):
            raise RequestError.invalid_params({"configId": config_id, "reason": "expert value must be a string id"})
        if value not in {item.value for item in self._experts}:
            raise RequestError.invalid_params({"configId": config_id, "value": value, "reason": "value not in options"})
        await self._require_usable_cwd(value, session.cwd)
        changed = session.expert_id != value
        session.expert_id = value
        options = self._expert_config_options(current_value=value)
        assert options is not None
        if changed:
            await self._persist(session_id, session)
            await self._emit(session_id, schema.ConfigOptionUpdate(config_options=options))
        return schema.SetSessionConfigOptionResponse(config_options=options)

    async def prompt(
        self,
        session_id: str,
        prompt: list[Any],
        idempotency_key: str | None = None,
        **kwargs: Any,
    ) -> Any:
        from acp.exceptions import RequestError
        from acp.experimental.v2 import schema

        _ = kwargs
        session = await self._require_session(session_id, active=True)
        blocks = _validate_prompt(prompt)
        key = _validate_idempotency_key(idempotency_key)
        fingerprint = _prompt_fingerprint(blocks)
        text = _prompt_text(blocks)

        async with session.lock:
            if not session.active:
                raise _not_found(session_id)
            if key and key in session.idempotency:
                recorded = session.idempotency[key]
                # A record restored from disk may predate fingerprints; it still names the same submission.
                if recorded.fingerprint and recorded.fingerprint != fingerprint:
                    raise RequestError.invalid_params(
                        {"idempotencyKey": key, "reason": "idempotency key reused with a different prompt"},
                    )
                if recorded.future is not None and not recorded.future.done():
                    waiter = recorded.future
                else:
                    return schema.PromptResponse(message_id=recorded.message_id)
            elif session.closing:
                # Closing keeps this prompt from being inserted.
                raise RequestError.request_cancelled({"sessionId": session_id})
            elif session.state != "idle" or session.held or (session.turn_task and not session.turn_task.done()):
                waiter = asyncio.get_running_loop().create_future()
                session.held.append(
                    _HeldPrompt(
                        fingerprint=fingerprint,
                        blocks=blocks,
                        text=text,
                        idempotency_key=key,
                        future=waiter,
                    ),
                )
                if key:
                    session.idempotency[key] = _IdempotentPrompt(message_id="", fingerprint=fingerprint, future=waiter)
            else:
                message_id = await self._insert_prompt(session_id, session, blocks, text, key, fingerprint)
                return schema.PromptResponse(message_id=message_id)

        try:
            message_id = await waiter
        except asyncio.CancelledError:
            await self._withdraw_held(session, waiter, key)
            raise
        return schema.PromptResponse(message_id=message_id)

    async def _insert_prompt(
        self,
        session_id: str,
        session: _V2Session,
        blocks: list[Any],
        text: str,
        key: str | None,
        fingerprint: str,
    ) -> str:
        from acp.experimental.v2 import schema

        expert_id = session.expert_id
        # Anything that can still fail runs before the message is inserted, so a
        # failure is a plain error response with nothing recorded for the prompt.
        harness = await self._resolve(expert_id)

        message_id = f"msg_{uuid4().hex}"
        content = _content_blocks(blocks)
        session.transcript.append({"kind": "user", "message_id": message_id, "content": content})
        if key:
            session.idempotency[key] = _IdempotentPrompt(message_id=message_id, fingerprint=fingerprint)
        titled = False
        if not session.title:
            session.title = _title_from(text)
            titled = bool(session.title)
        session.updated_at = datetime.now(UTC)
        session.turn_expert_id = expert_id
        session.turn_harness = harness
        session.turn_thread_id = self._thread_id(session_id, expert_id)
        session.cancel_event = asyncio.Event()
        session.state = "running"
        await self._persist(session_id, session)
        try:
            with contextlib.suppress(Exception):
                # The message is inserted; a failed notification must not turn the response into an error.
                await self._emit(session_id, schema.UserMessageUpdate(message_id=message_id, content=content))
                if titled:
                    await self._emit(
                        session_id,
                        schema.SessionInfoUpdate(title=session.title, updated_at=session.updated_at),
                    )
        finally:
            # The turn starts even if this request is cancelled here, so the session never stays "running" idle.
            session.turn_task = asyncio.create_task(
                self._run_turn(session_id, text, message_id),
                name=f"acp-v2-turn-{session_id}",
            )
        return message_id

    async def _run_turn(self, session_id: str, text: str, message_id: str) -> None:
        session = self._sessions[session_id]
        cancel_event = session.cancel_event or asyncio.Event()
        projector = TurnProjector()
        message_ids: dict[tuple[bool, int], str] = {}
        stop_reason = "end_turn"
        failure: BaseException | None = None
        try:
            await self._emit_state(session_id, state="running")
            request: dict[str, Any] = {
                # The harness stores this id with the message, so a later replay reports the same one.
                "messages": [{"role": "user", "content": text, "id": message_id}],
                "thread_id": session.turn_thread_id,
                "source": "acp",
            }
            if session.turn_expert_id:
                request["agent_id"] = session.turn_expert_id
            if session.cwd:
                # The expert works in the client's project for this turn.
                request["working_dir"] = session.cwd
            if await self._run_streams(session_id, session, request, projector, message_ids, cancel_event):
                stop_reason = "cancelled"
        except asyncio.CancelledError:
            stop_reason = "cancelled"
            raise
        except Exception as exc:
            if cancel_event.is_set():
                stop_reason = "cancelled"
            else:
                stop_reason = "error"
                failure = exc
                logger.exception("ACP v2 prompt error: session=%s", session_id)
        finally:
            final_status = {"cancelled": "cancelled", "error": "failed"}.get(stop_reason, "completed")
            with contextlib.suppress(Exception):
                for event in projector.finish(final_status):
                    if not isinstance(event, ApprovalEvent):
                        await self._apply(session_id, session, event, message_ids)
            session.cancel_event = None
            session.turn_harness = None
            session.updated_at = datetime.now(UTC)
            with contextlib.suppress(Exception):
                await self._emit_state(session_id, state="idle", stop_reason=stop_reason, failure=failure)
            session.state = "idle"
            await self._persist(session_id, session)
            await self._release_held(session_id, session)

    async def _run_streams(
        self,
        session_id: str,
        session: _V2Session,
        request: dict[str, Any],
        projector: TurnProjector,
        message_ids: dict[tuple[bool, int], str],
        cancel_event: asyncio.Event,
    ) -> bool:
        """Run the turn, pausing whenever the agent asks for approval. True when it was cancelled."""
        harness = session.turn_harness
        stream = harness.stream(request)
        while True:
            approval = await self._drain(session_id, session, stream, projector, message_ids, cancel_event)
            if cancel_event.is_set():
                return True
            if approval is None:
                return False
            decisions = await self._decide(session_id, session, projector, message_ids, approval, cancel_event)
            if decisions is None:
                return True
            resume = getattr(harness, "resume_hitl", None)
            if not callable(resume):
                raise RuntimeError("this agent cannot continue after an approval request")
            stream = resume(session.turn_thread_id, decisions)

    async def _drain(
        self,
        session_id: str,
        session: _V2Session,
        stream: Any,
        projector: TurnProjector,
        message_ids: dict[tuple[bool, int], str],
        cancel_event: asyncio.Event,
    ) -> ApprovalEvent | None:
        """Forward one harness stream; return the approval request it stopped on, if any."""
        approval: ApprovalEvent | None = None
        try:
            async for chunk in stream:
                if cancel_event.is_set():
                    break
                for event in projector.feed(chunk):
                    if isinstance(event, ApprovalEvent):
                        approval = event
                        continue
                    await self._apply(session_id, session, event, message_ids)
        finally:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except ASYNC_DEFENSIVE_OP_ERRORS:
                    logger.debug("ACP v2: stream aclose failed for session=%s", session_id, exc_info=True)
        return approval

    async def _apply(
        self,
        session_id: str,
        session: _V2Session,
        event: TextEvent | ToolEvent | UsageEvent | TextRunEnd | SubagentEvent | CompactionEvent,
        message_ids: dict[tuple[bool, int], str],
    ) -> None:
        """Record one turn event in the transcript and send it to the client."""
        from acp.experimental.v2 import schema

        if not isinstance(event, TextEvent | ToolEvent):
            await self._apply_v2_only(session_id, session, event, message_ids)
            return

        if isinstance(event, TextEvent):
            message_id = message_ids.setdefault((event.thought, event.segment), f"msg_{uuid4().hex}")
            kind = "thought" if event.thought else "agent"
            entry = next(
                (
                    item
                    for item in reversed(session.transcript)
                    if item.get("kind") == kind and item.get("message_id") == message_id
                ),
                None,
            )
            if entry is None:
                session.transcript.append({"kind": kind, "message_id": message_id, "content": event.text})
            else:
                entry["content"] += event.text
            content = schema.TextContentBlock(type="text", text=event.text)
            chunk_cls = schema.AgentThoughtChunk if event.thought else schema.AgentMessageChunk
            await self._emit(session_id, chunk_cls(message_id=message_id, content=content))
            return

        entry = next((item for item in session.transcript if item.get("tool_call_id") == event.tool_call_id), None)
        if entry is None:
            entry = _tool_entry(event.tool_call_id, event.name or "tool")
            session.transcript.append(entry)
        # Only fields that changed are sent: an explicit null would reset the client's value.
        fields: dict[str, Any] = {"tool_call_id": event.tool_call_id}
        if event.name:
            entry["name"] = entry["title"] = event.name
            entry["tool_kind"] = tool_kind(event.name)
            fields.update(name=event.name, title=event.name, kind=entry["tool_kind"])
        if event.status:
            entry["status"] = event.status
            fields["status"] = event.status
        if event.has_raw_input:
            entry["raw_input"] = event.raw_input
            fields["raw_input"] = event.raw_input
        if event.output is not None:
            entry["output"] = event.output
            fields["content"] = [_text_tool_content(event.output)]
        await self._emit(session_id, schema.SessionToolCallUpdate(**fields))

    async def _apply_v2_only(
        self,
        session_id: str,
        session: _V2Session,
        event: UsageEvent | TextRunEnd | SubagentEvent | CompactionEvent,
        message_ids: dict[tuple[bool, int], str],
    ) -> None:
        """Send the v2 updates that have no v1 equivalent."""
        from acp.experimental.v2 import schema

        if isinstance(event, UsageEvent):
            update = _usage(event.usage, session.turn_harness)
            if update is not None:
                await self._emit(session_id, update)
            return
        if isinstance(event, TextRunEnd):
            # v2 whole-message upsert: the finished run's full text replaces the streamed chunks.
            message_id = message_ids.get((event.thought, event.segment))
            kind = "thought" if event.thought else "agent"
            entry = next(
                (
                    item
                    for item in reversed(session.transcript)
                    if item.get("message_id") == message_id and item.get("kind") == kind
                ),
                None,
            )
            text = str(entry.get("content") or "") if entry else ""
            if message_id and text:
                content = schema.TextContentBlock(type="text", text=text)
                cls = schema.AgentThoughtUpdate if event.thought else schema.AgentMessageUpdate
                await self._emit(session_id, cls(message_id=message_id, content=[content]))
            return
        if isinstance(event, SubagentEvent):
            await self._emit_subagent(session_id, session, event)
            return
        await self._emit_compaction(session_id, session, event)

    async def _emit_subagent(self, session_id: str, session: _V2Session, event: SubagentEvent) -> None:
        """A ``task`` tool call is a child session in v2: announce it when it starts, close it when it ends."""
        from acp.experimental.v2 import schema

        child_id = session.subagents.get(event.tool_call_id)
        if child_id is None:
            child_id = f"sub_{uuid4().hex}"
            session.subagents[event.tool_call_id] = child_id
        if event.phase == "started":
            update = schema.SessionSubagentUpdate(
                session_id=child_id,
                title=event.title or "subagent",
                capabilities=schema.SubagentSessionCapabilities(),
                state=schema.RunningState(state="running"),
            )
        else:
            update = schema.SessionSubagentUpdate(
                session_id=child_id,
                title=event.title or None,
                description=event.description or None,
                capabilities=schema.SubagentSessionCapabilities(),
                state=schema.IdleState(state="idle", stop_reason="end_turn"),
            )
        await self._emit(session_id, update)

    async def _emit_compaction(self, session_id: str, session: _V2Session, event: CompactionEvent) -> None:
        """Report that older history was replaced by a summary, then stream the summary."""
        from acp.experimental.v2 import schema

        compaction_id = f"cmp_{uuid4().hex}"
        session.compactions += 1
        await self._emit(
            session_id,
            schema.SessionCompactionUpdate(compaction_id=compaction_id, status="completed"),
        )
        if event.summary:
            await self._emit(
                session_id,
                schema.SessionCompactionSummaryChunk(
                    compaction_id=compaction_id,
                    content=schema.TextContentBlock(type="text", text=event.summary),
                ),
            )

    async def _decide(
        self,
        session_id: str,
        session: _V2Session,
        projector: TurnProjector,
        message_ids: dict[tuple[bool, int], str],
        approval: ApprovalEvent,
        cancel_event: asyncio.Event,
    ) -> list[dict[str, Any]] | None:
        """Ask the client about each paused action. ``None`` means the work was cancelled."""
        actions = approval_actions(approval.request)
        if not actions:
            raise RuntimeError("the agent paused for input that ACP cannot relay")
        decisions: list[dict[str, Any]] = []
        waiting = False
        for action in actions:
            name = str(action.get("name") or "tool")
            if not action_can_be_approved(approval.request, name):
                decisions.append(reject_decision(_UNANSWERABLE_MESSAGE))
                await self._end_tool(session_id, session, projector, message_ids, projector.claim_open_tool(name))
                continue
            if not waiting:
                waiting = True
                await self._emit_state(session_id, state="requires_action")
            tool_id = await self._tool_for_action(session_id, session, projector, message_ids, action)
            approved = await self._ask_permission(session_id, session, tool_id, action, cancel_event)
            if approved is None:
                return None
            if not approved:
                await self._end_tool(session_id, session, projector, message_ids, tool_id)
            decisions.append(APPROVE_DECISION if approved else reject_decision(_REJECTED_MESSAGE))
        if waiting:
            await self._emit_state(session_id, state="running")
        return decisions

    async def _tool_for_action(
        self,
        session_id: str,
        session: _V2Session,
        projector: TurnProjector,
        message_ids: dict[tuple[bool, int], str],
        action: dict[str, Any],
    ) -> str:
        """The tool call an approval is about; announce one when the stream never reported it."""
        name = str(action.get("name") or "tool")
        tool_id = projector.claim_open_tool(name)
        if tool_id is not None:
            return tool_id
        announced = projector.announce(name, action["args"]) if "args" in action else projector.announce(name)
        await self._apply(session_id, session, announced, message_ids)
        return announced.tool_call_id

    async def _end_tool(
        self,
        session_id: str,
        session: _V2Session,
        projector: TurnProjector,
        message_ids: dict[tuple[bool, int], str],
        tool_id: str | None,
    ) -> None:
        """A tool call the user did not approve is cancelled, not left pending."""
        event = projector.close_tool(tool_id, "cancelled") if tool_id else None
        if event is not None:
            await self._apply(session_id, session, event, message_ids)

    async def _ask_permission(
        self,
        session_id: str,
        session: _V2Session,
        tool_id: str,
        action: dict[str, Any],
        cancel_event: asyncio.Event,
    ) -> bool | None:
        from acp.experimental.v2 import schema

        name = str(action.get("name") or "tool")
        if self._conn is None or not session.active:
            # Nobody can answer, and an unanswered request is never an approval.
            return False

        subject_fields: dict[str, Any] = {
            "tool_call_id": tool_id,
            "title": name,
            "name": name,
            "kind": tool_kind(name),
        }
        if action.get("args") is not None:
            subject_fields["raw_input"] = action["args"]
        ask = asyncio.ensure_future(
            self._conn.request_permission(
                session_id=session_id,
                title=f"Allow {name}",
                description=str(action.get("description") or "") or None,
                options=[
                    schema.PermissionOption(option_id=_ALLOW_OPTION_ID, name="Allow", kind="allow_once"),
                    schema.PermissionOption(option_id=_REJECT_OPTION_ID, name="Reject", kind="reject_once"),
                ],
                subject=schema.ToolCallPermissionSubjectVariant(
                    type="tool_call",
                    tool_call=schema.ToolCallUpdate(**subject_fields),
                ),
            ),
        )
        stop = asyncio.ensure_future(cancel_event.wait())
        try:
            await asyncio.wait({ask, stop}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stop.cancel()
        if cancel_event.is_set() or not ask.done():
            if not ask.done():
                # Cancelling the pending call makes the connection send ``$/cancel_request``.
                ask.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await ask
            return None
        try:
            response = ask.result()
        except Exception:
            logger.warning("ACP v2: permission request failed for session=%s", session_id, exc_info=True)
            return False
        outcome = getattr(response, "outcome", None)
        return getattr(outcome, "outcome", "") == "selected" and getattr(outcome, "option_id", "") == _ALLOW_OPTION_ID

    async def _release_held(self, session_id: str, session: _V2Session) -> None:
        from acp.exceptions import RequestError

        async with session.lock:
            if not session.active or session.closing:
                self._fail_held(session, RequestError.request_cancelled({"sessionId": session_id}))
                return
            while session.held:
                held = session.held.pop(0)
                try:
                    message_id = await self._insert_prompt(
                        session_id,
                        session,
                        held.blocks,
                        held.text,
                        held.idempotency_key,
                        held.fingerprint,
                    )
                except Exception as exc:
                    # Nothing was inserted, so the key stays free for a retry.
                    if held.idempotency_key:
                        session.idempotency.pop(held.idempotency_key, None)
                    if not held.future.done():
                        held.future.set_exception(exc)
                    continue
                if not held.future.done():
                    held.future.set_result(message_id)
                return

    async def _withdraw_held(self, session: _V2Session, waiter: asyncio.Future[str], key: str | None) -> None:
        from acp.exceptions import RequestError

        async with session.lock:
            remaining: list[_HeldPrompt] = []
            withdrawn = False
            for held in session.held:
                if held.future is waiter or (key is not None and held.idempotency_key == key):
                    withdrawn = True
                    if held.idempotency_key:
                        session.idempotency.pop(held.idempotency_key, None)
                    if not held.future.done():
                        held.future.set_exception(RequestError.request_cancelled())
                    continue
                remaining.append(held)
            session.held = remaining
            if withdrawn:
                return
            recorded = session.idempotency.get(key) if key else None
            if recorded is not None and recorded.future is waiter and not recorded.message_id:
                session.idempotency.pop(key or "", None)

    def _fail_held(self, session: _V2Session, error: BaseException) -> None:
        held_items = session.held
        session.held = []
        for held in held_items:
            if held.idempotency_key:
                session.idempotency.pop(held.idempotency_key, None)
            if not held.future.done():
                held.future.set_exception(error)

    async def cancel_session(self, session_id: str, **kwargs: Any) -> None:
        _ = kwargs
        session = self._sessions.get(session_id)
        if session is None or not session.active:
            return
        await self._stop_foreground(session_id, session)

    async def close_session(self, session_id: str, **kwargs: Any) -> Any:
        from acp.experimental.v2 import schema

        _ = kwargs
        session = self._sessions.get(session_id)
        if session is None or not session.active:
            return schema.CloseSessionResponse()
        # From here a new prompt is answered as cancelled instead of starting work behind the close.
        session.closing = True
        try:
            await self._stop_foreground(session_id, session)
            task = session.turn_task
            if task is not None and not task.done():
                await asyncio.wait({task})
        finally:
            session.active = False
            session.closing = False
            session.held_updates = []
        return schema.CloseSessionResponse()

    async def _stop_foreground(self, session_id: str, session: _V2Session) -> None:
        from acp.exceptions import RequestError

        async with session.lock:
            self._fail_held(session, RequestError.request_cancelled({"sessionId": session_id}))
            if session.cancel_event is not None:
                session.cancel_event.set()
            harness = session.turn_harness
            thread_id = session.turn_thread_id
        cancel = getattr(harness, "cancel", None) if harness is not None else None
        if callable(cancel) and thread_id:
            try:
                cancel(thread_id)
            except ASYNC_DEFENSIVE_OP_ERRORS:
                logger.debug("ACP v2: harness cancel failed for session=%s", session_id, exc_info=True)


def _usage(raw: dict[str, Any], harness: Any) -> Any:
    """Build the v2 ``UsageUpdate`` for one model call.

    ``used`` is the prompt size of the call, which is the context the model was
    given; ``size`` is the expert's context window. ``cost`` is left unset: the
    harness does not price tokens, and omitting it keeps the client's value.
    """
    from acp.experimental.v2 import schema

    used = raw.get("input_tokens")
    if not isinstance(used, int) or isinstance(used, bool) or used <= 0:
        return None
    size_fn = getattr(harness, "_default_max_input_tokens", None)
    size = size_fn() if callable(size_fn) else 0
    return schema.UsageUpdate(used=used, size=int(size) if size and size > 0 else used)


def _tool_entry(tool_call_id: str, name: str) -> dict[str, Any]:
    return {
        "kind": "tool",
        "tool_call_id": tool_call_id,
        "title": name,
        "name": name,
        "tool_kind": tool_kind(name),
        "status": "pending",
    }


def _text_tool_content(text: str) -> Any:
    from acp.experimental.v2 import schema

    return schema.ContentToolCallContent(type="content", content=schema.TextContentBlock(type="text", text=text))


def _replay_type(replay_from: Any | None) -> str | None:
    if replay_from is None:
        return None
    if isinstance(replay_from, dict):
        return str(replay_from.get("type") or "")
    return str(getattr(replay_from, "type", "") or "")


def _validate_prompt(prompt: Sequence[Any]) -> list[Any]:
    from acp.exceptions import RequestError

    if not prompt:
        raise RequestError.invalid_params({"reason": "prompt must not be empty"})
    blocks = list(prompt)
    for block in blocks:
        kind = _block_type(block)
        if kind not in _BASELINE_PROMPT_TYPES:
            raise RequestError.invalid_params({"type": kind, "reason": "unsupported prompt content"})
        if kind == "resource_link" and (not _block_field(block, "uri") or not _block_field(block, "name")):
            raise RequestError.invalid_params({"reason": "resource_link requires uri and name"})
    return blocks


def _validate_idempotency_key(key: str | None) -> str | None:
    from acp.exceptions import RequestError

    if key is None:
        return None
    if not isinstance(key, str) or not 1 <= len(key) <= 255:
        raise RequestError.invalid_params(
            {"idempotencyKey": key, "reason": "idempotencyKey must be 1 to 255 characters"},
        )
    return key


def _transcript_update(item: dict[str, Any]) -> Any:
    from acp.experimental.v2 import schema

    kind = item["kind"]
    if kind == "user":
        return schema.UserMessageUpdate(message_id=item["message_id"], content=item["content"])
    if kind == "thought":
        return schema.AgentThoughtUpdate(
            message_id=item["message_id"],
            content=[schema.TextContentBlock(type="text", text=item["content"])],
        )
    if kind == "tool":
        fields: dict[str, Any] = {
            "tool_call_id": item["tool_call_id"],
            "title": item.get("title") or "tool",
            "name": item.get("name") or "tool",
            "kind": item.get("tool_kind") or "other",
            "status": item.get("status") or "pending",
        }
        if item.get("raw_input") is not None:
            fields["raw_input"] = item["raw_input"]
        if item.get("output"):
            fields["content"] = [_text_tool_content(str(item["output"]))]
        return schema.SessionToolCallUpdate(**fields)
    return schema.AgentMessageUpdate(
        message_id=item["message_id"],
        content=[schema.TextContentBlock(type="text", text=str(item.get("content") or ""))],
    )


def build_harness_acp_v2_agent(
    harness: Any | None = None,
    *,
    agent_id: str = "",
    experts: Sequence[ACPExpertOption] | None = None,
    resolve_harness: ExpertResolver | None = None,
    session_store: ACPSessionStore | None = None,
) -> HarnessACPV2Agent:
    """Build a v2 ACP agent wrapper around a harness (for tests and the router)."""
    return HarnessACPV2Agent(
        harness,
        agent_id=agent_id,
        experts=experts,
        resolve_harness=resolve_harness,
        session_store=session_store,
    )
