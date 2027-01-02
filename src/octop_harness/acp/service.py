"""High-level ACP service for delegated external agent sessions."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from octop_harness.acp.client import ACPHostedClient
from octop_harness.acp.mcp_servers import (
    acp_mcp_servers_from_specs,
    mcp_fingerprint,
    split_supported_mcp_servers,
)
from octop_harness.acp.models import (
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    ACPConfig,
    ACPConfigurationError,
    ACPRunnerConfig,
    ACPSessionError,
)
from octop_harness.acp.permission_mode import mode_switch_notice, select_session_mode
from octop_harness.acp.session_index import (
    AcpSessionIndex,
    collaboration_notice,
    resume_or_create_session,
    session_index_path,
)
from octop_harness.backends.utils import ASYNC_DEFENSIVE_OP_ERRORS
from octop_harness.runtime_env import resolve_acp_spawn_env

logger = logging.getLogger(__name__)

MessageHandler = Callable[[dict[str, Any], bool], Awaitable[None]]

_STDERR_CHUNK_BYTES = 64 * 1024
_STDERR_LINE_BYTES = 4 * 1024


def _kill_process_tree(process: Any) -> None:
    # A reaped child's pid may already belong to an unrelated process.
    if getattr(process, "returncode", None) is not None:
        return
    pid = getattr(process, "pid", None)
    if not isinstance(pid, int):
        return
    try:
        import psutil
    except ImportError:
        with contextlib.suppress(OSError):
            process.kill()
        return
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    for child in parent.children(recursive=True):
        with contextlib.suppress(psutil.NoSuchProcess):
            child.kill()
    with contextlib.suppress(psutil.NoSuchProcess):
        parent.kill()


def _log_stderr(runner: str, line: bytes) -> None:
    text = line[:_STDERR_LINE_BYTES].decode("utf-8", "replace").rstrip()
    if text:
        logger.debug("ACP runner %s stderr: %s", runner, text)


async def _drain_stderr(stream: Any, runner: str) -> None:
    """Keep reading the child's stderr so it never blocks on a full pipe."""
    pending = b""
    try:
        while True:
            chunk = await stream.read(_STDERR_CHUNK_BYTES)
            if not chunk:
                break
            *lines, pending = (pending + chunk).split(b"\n")
            for line in lines:
                _log_stderr(runner, line)
            if len(pending) > _STDERR_LINE_BYTES:
                _log_stderr(runner, pending)
                pending = b""
    except (OSError, ValueError):
        return
    _log_stderr(runner, pending)


async def _cancel_task(task: asyncio.Task[Any]) -> None:
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def _retrieve_exception(task: asyncio.Task[Any]) -> None:
    """A stopped turn's prompt may fail after nobody awaits it any more."""
    if not task.cancelled():
        task.exception()


def _stop_reason(response: Any) -> str | None:
    return str(getattr(response, "stop_reason", "") or "") or None


@dataclass
class _Conversation:
    thread_id: str
    runner: str
    acp_session_id: str
    cwd: str
    conn: Any
    process: Any
    client: ACPHostedClient
    exit_stack: AsyncExitStack
    turn_lock: asyncio.Lock
    prompt_task: asyncio.Task[Any] | None = None
    load_supported: bool = False
    # Fingerprint of the MCP servers the agent actually accepted.
    mcp_key: str = ""
    mcp_degraded: bool = False
    mcp_notice_sent: bool = False
    current_mode_id: str | None = None
    available_modes: tuple[Any, ...] = ()
    default_mode_id: str | None = None
    # Set when the mode is switched through a ``mode`` config option.
    mode_config_id: str | None = None
    mcp_capabilities: Any = None
    # Fingerprint the agent refused, and whether attaching it was tried again.
    mcp_rejected_key: str = ""
    mcp_retried: bool = False
    resume_failed: bool = False
    # ``session/cancel`` was sent and the prompt has not returned yet.
    cancel_requested: bool = False
    last_used: float = field(default_factory=time.monotonic)


@dataclass
class _OpenGate:
    lock: asyncio.Lock
    users: int = 0


class ACPService:
    # How long a stopped turn may take to return before the session is reported busy.
    cancel_grace_seconds: float = 10.0

    def __init__(self, *, config: ACPConfig) -> None:
        self.config = config
        self._lock = asyncio.Lock()
        self._sessions: dict[tuple[str, str], _Conversation] = {}
        self._open_gates: dict[tuple[str, str], _OpenGate] = {}
        self._background: set[asyncio.Task[Any]] = set()
        # Loop that owns the child processes; only it can close them gracefully.
        self._loop: asyncio.AbstractEventLoop | None = None

    async def run_turn(
        self,
        *,
        thread_id: str,
        runner: str,
        prompt_blocks: list[dict[str, Any]],
        cwd: str,
        on_message: MessageHandler,
        restart: bool = False,
        require_existing: bool = False,
        mcp_servers: Mapping[str, Any] | None = None,
        locale: str = "",
        permission_mode: str = "ask",
        session_mode: str = "",
        supersede_pending: bool = False,
    ) -> dict[str, Any]:
        """Send one prompt and wait for the answer or a permission request.

        ``supersede_pending`` stops a turn that is still waiting on an approval
        nobody answered, so a new message is not rejected because of it.
        """
        await self._evict_idle(keep=(thread_id, runner))
        attached = None if mcp_servers is None else acp_mcp_servers_from_specs(mcp_servers)
        reopened = False
        if restart:
            await self.close_thread_session(thread_id=thread_id, runner=runner, cwd=cwd, forget=True)
        elif attached is not None:
            existing = await self.get_session(thread_id, runner)
            # A busy session is settled under its turn lock first; do not reload it mid-turn.
            if existing is not None and not self._busy(existing) and await self._reload_mcp(existing, attached):
                await self.close_thread_session(thread_id=thread_id, runner=runner, cwd=cwd, forget=True)
                reopened = True

        conversation = await self._get_or_create_session(
            thread_id=thread_id,
            runner=runner,
            cwd=cwd,
            require_existing=require_existing,
            mcp_servers=attached,
        )
        async with conversation.turn_lock:
            await self._settle_previous_turn(conversation, supersede_pending=supersede_pending)
            conversation.last_used = time.monotonic()
            # The directory and its permission boundary were fixed when the session opened.
            mode_notice = await self._apply_permission_mode(
                conversation,
                permission_mode,
                session_mode=session_mode,
                locale=locale,
            )
            conversation.client.start_prompt(on_message)
            await self._send_notices(conversation, on_message, reopened=reopened, locale=locale, extra=mode_notice)
            conversation.cancel_requested = False
            conversation.prompt_task = asyncio.create_task(
                conversation.conn.prompt(
                    session_id=conversation.acp_session_id,
                    prompt=self._prompt_blocks_to_models(prompt_blocks),
                ),
            )
            conversation.prompt_task.add_done_callback(_retrieve_exception)
            return await self._wait_for_prompt_outcome(conversation=conversation)

    async def resume_permission(
        self,
        *,
        acp_session_id: str,
        option_id: str,
        on_message: MessageHandler,
        tool_call_id: str | None = None,
        cancelled: bool = False,
    ) -> dict[str, Any]:
        """Answer a waiting permission request and continue the turn.

        The oldest request is answered unless ``tool_call_id`` names another.
        ``cancelled`` answers with the ACP ``cancelled`` outcome instead of an option.
        """
        conversation = await self._find_session_by_acp_id(acp_session_id)
        if conversation is None:
            raise ACPSessionError(f"Session not found: {acp_session_id}")
        if conversation.client.find_pending_permission(tool_call_id) is None:
            raise ACPSessionError(f"Session {acp_session_id} has no pending permission request")
        if conversation.prompt_task is None or conversation.prompt_task.done():
            raise ACPSessionError(f"Session {acp_session_id} is not awaiting permission resume")

        async with conversation.turn_lock:
            conversation.last_used = time.monotonic()
            conversation.client.resume_prompt(on_message)
            if cancelled:
                conversation.client.cancel_permission(tool_call_id)
            else:
                conversation.client.resolve_permission(option_id, tool_call_id)
            return await self._wait_for_prompt_outcome(conversation=conversation)

    async def close_thread_session(
        self,
        *,
        thread_id: str,
        runner: str,
        cwd: str | None = None,
        forget: bool = False,
    ) -> None:
        async with self._lock:
            conversation = self._sessions.pop((thread_id, runner), None)
        try:
            if forget:
                # The index lives in the directory the session was opened in.
                store_cwd = (conversation.cwd if conversation is not None else None) or cwd
                if store_cwd:
                    index = AcpSessionIndex(session_index_path(store_cwd))
                    await asyncio.to_thread(index.forget, thread_id, runner)
        finally:
            if conversation is not None:
                await self._close_conversation(conversation)

    async def close_thread_sessions(self, *, thread_id: str) -> None:
        """Close all live runners for one thread without changing saved session IDs."""
        async with self._lock:
            keys = [key for key in self._sessions if key[0] == thread_id]
            conversations = [self._sessions.pop(key) for key in keys]
        await self._close_many(conversations)

    async def close_all_sessions(self) -> None:
        async with self._lock:
            conversations = list(self._sessions.values())
            self._sessions.clear()
        await self._close_many(conversations)

    def has_sessions(self) -> bool:
        return bool(self._sessions)

    def kill_all_sessions(self) -> None:
        """Kill every child process tree without the event loop.

        For interpreter exit and for threads that cannot reach the loop owning
        the sessions: a graceful ACP close is impossible there, but the child
        processes must not outlive the service.
        """
        conversations = list(self._sessions.values())
        self._sessions.clear()
        for conversation in conversations:
            _kill_process_tree(conversation.process)

    async def get_session(self, thread_id: str, runner: str) -> _Conversation | None:
        async with self._lock:
            return self._sessions.get((thread_id, runner))

    async def get_pending_permission(
        self,
        *,
        thread_id: str,
        runner: str,
        tool_call_id: str | None = None,
    ) -> Any | None:
        """The oldest waiting permission request, or the one for ``tool_call_id``."""
        conversation = await self.get_session(thread_id, runner)
        if conversation is None:
            return None
        return conversation.client.find_pending_permission(tool_call_id)

    async def turn_in_progress(self, *, thread_id: str, runner: str) -> bool:
        conversation = await self.get_session(thread_id, runner)
        return conversation is not None and self._busy(conversation)

    async def cancel_turn(self, *, thread_id: str, runner: str, wait_seconds: float | None = None) -> bool:
        """Stop the running turn. True when it ended within the wait."""
        conversation = await self.get_session(thread_id, runner)
        if conversation is None:
            return False
        prompt_task = conversation.prompt_task
        if prompt_task is None or prompt_task.done():
            return False
        await self._request_stop(conversation)
        timeout = self.cancel_grace_seconds if wait_seconds is None else wait_seconds
        await asyncio.wait({prompt_task}, timeout=timeout)
        return prompt_task.done()

    def _get_runner_config(self, runner: str) -> ACPRunnerConfig:
        runner_config = self.config.runners.get(runner)
        if runner_config is None:
            raise ACPConfigurationError(f"Unknown ACP runner: {runner}", runner=runner)
        if not runner_config.enabled:
            raise ACPConfigurationError(f"ACP runner '{runner}' is disabled", runner=runner)
        return runner_config

    @staticmethod
    def _busy(conversation: _Conversation) -> bool:
        prompt_task = conversation.prompt_task
        return prompt_task is not None and not prompt_task.done()

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        """Run ``coro`` detached, keeping a reference so it is not collected mid-flight."""
        task = asyncio.get_running_loop().create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    async def _evict_idle(self, *, keep: tuple[str, str]) -> None:
        """Close sessions nobody used for a while. The one being used now is kept."""
        limit = float(getattr(self.config, "idle_timeout_seconds", DEFAULT_IDLE_TIMEOUT_SECONDS) or 0)
        if limit <= 0:
            return
        now = time.monotonic()
        async with self._lock:
            stale = [
                key
                for key, conversation in self._sessions.items()
                if key != keep
                and not self._busy(conversation)
                and not conversation.turn_lock.locked()
                and conversation.client.pending_permission is None
                and now - conversation.last_used > limit
            ]
            conversations = [self._sessions.pop(key) for key in stale]
        if conversations:
            logger.info("ACP closing %d idle session(s)", len(conversations))
            await self._close_many(conversations)

    async def _settle_previous_turn(self, conversation: _Conversation, *, supersede_pending: bool) -> None:
        """Make sure no earlier prompt is still running on this session."""
        prompt_task = conversation.prompt_task
        if prompt_task is None or prompt_task.done():
            return
        session_id = conversation.acp_session_id
        waiting = conversation.client.pending_permission is not None
        if waiting and supersede_pending:
            await self._request_stop(conversation)
        if not conversation.cancel_requested:
            if waiting:
                raise ACPSessionError(f"Session {session_id} is waiting for permission")
            raise ACPSessionError(f"Session {session_id} is already processing a turn")
        # The agent was told to stop; give it a moment to return the prompt.
        await asyncio.wait({prompt_task}, timeout=self.cancel_grace_seconds)
        if not prompt_task.done():
            raise ACPSessionError(
                f"Session {session_id} is still stopping its previous turn; retry shortly or close the session",
            )

    async def _send_notices(
        self,
        conversation: _Conversation,
        on_message: MessageHandler,
        *,
        reopened: bool,
        locale: str,
        extra: str,
    ) -> None:
        parts: list[str] = []
        if not conversation.mcp_notice_sent:
            notice = collaboration_notice(
                degraded=conversation.mcp_degraded,
                reopened=reopened,
                resume_failed=conversation.resume_failed,
                locale=locale,
            )
            if notice:
                parts.append(notice)
                conversation.mcp_notice_sent = True
        if extra:
            parts.append(extra)
        if parts:
            await on_message({"type": "notice", "text": "\n".join(parts)}, False)

    async def _reload_mcp(self, conversation: _Conversation, servers: Sequence[Any]) -> bool:
        """Attach ``servers`` when they differ. True means the session must be reopened."""
        sendable, dropped = split_supported_mcp_servers(servers, conversation.mcp_capabilities)
        key = mcp_fingerprint(sendable)
        if conversation.mcp_key == key:
            return False
        rejected_before = conversation.mcp_rejected_key == key
        if rejected_before and conversation.mcp_retried:
            return False
        if conversation.load_supported:
            conversation.mcp_retried = rejected_before
            try:
                await conversation.conn.load_session(
                    cwd=conversation.cwd,
                    session_id=conversation.acp_session_id,
                    mcp_servers=list(sendable),
                )
            except Exception:
                logger.warning(
                    "ACP could not refresh MCP servers for %s",
                    conversation.acp_session_id,
                    exc_info=True,
                )
            else:
                conversation.mcp_key = key
                conversation.mcp_rejected_key = ""
                conversation.mcp_degraded = bool(dropped)
                return False
        # The agent already refused this exact list: reopening would only discard the conversation.
        return not rejected_before

    @asynccontextmanager
    async def _opening(self, key: tuple[str, str]) -> AsyncIterator[None]:
        """Let one caller at a time open the session for ``key``."""
        gate = self._open_gates.setdefault(key, _OpenGate(asyncio.Lock()))
        gate.users += 1
        try:
            async with gate.lock:
                yield
        finally:
            gate.users -= 1
            if gate.users == 0:
                self._open_gates.pop(key, None)

    async def _get_or_create_session(
        self,
        *,
        thread_id: str,
        runner: str,
        cwd: str,
        require_existing: bool,
        mcp_servers: Sequence[Any] | None = None,
    ) -> _Conversation:
        runner_config = self._get_runner_config(runner)
        # Held across the open so two first turns do not each spawn an agent.
        async with self._opening((thread_id, runner)):
            async with self._lock:
                existing = self._sessions.get((thread_id, runner))

            if existing is not None:
                if existing.process.returncode is None:
                    return existing
                await self.close_thread_session(thread_id=thread_id, runner=runner)
                if require_existing:
                    raise ACPSessionError(
                        f"ACP session for runner '{runner}' is no longer active; call start first",
                    )
            elif require_existing:
                raise ACPSessionError(
                    f"no bound ACP session found for runner '{runner}' in current thread",
                )

            conversation = await self._open_conversation(
                thread_id=thread_id,
                runner=runner,
                cwd=cwd or ".",
                runner_config=runner_config,
                mcp_servers=mcp_servers,
            )
            async with self._lock:
                self._sessions[(thread_id, runner)] = conversation
            return conversation

    async def _find_session_by_acp_id(self, acp_session_id: str) -> _Conversation | None:
        async with self._lock:
            for session in self._sessions.values():
                if session.acp_session_id == acp_session_id:
                    return session
        return None

    async def _open_conversation(
        self,
        *,
        thread_id: str,
        runner: str,
        cwd: str,
        runner_config: ACPRunnerConfig,
        mcp_servers: Sequence[Any] | None = None,
    ) -> _Conversation:
        from acp import PROTOCOL_VERSION, spawn_agent_process
        from acp.schema import ClientCapabilities, Implementation

        client = ACPHostedClient(runner_name=runner, runner_config=runner_config, cwd=cwd)
        exit_stack = AsyncExitStack()
        spawn_env = resolve_acp_spawn_env(workspace_dir=cwd, runner_env=runner_config.env)
        process: Any = None
        try:
            conn, process = await exit_stack.enter_async_context(
                spawn_agent_process(
                    client,  # type: ignore[arg-type]
                    runner_config.command,
                    *runner_config.args,
                    cwd=cwd,
                    env=spawn_env,
                    transport_kwargs={"limit": runner_config.stdio_buffer_limit_bytes},
                ),
            )
            self._loop = asyncio.get_running_loop()
            stderr = getattr(process, "stderr", None)
            if stderr is not None:
                exit_stack.push_async_callback(_cancel_task, asyncio.create_task(_drain_stderr(stderr, runner)))
            initialized = await conn.initialize(
                protocol_version=PROTOCOL_VERSION,
                client_capabilities=ClientCapabilities(),
                client_info=Implementation(name="octop-harness-acp", version="0.1.0"),
            )
            if initialized.protocol_version != PROTOCOL_VERSION:
                raise ACPSessionError(f"Protocol mismatch: {initialized.protocol_version}")
            capabilities = getattr(initialized, "agent_capabilities", None)
            load_supported = bool(getattr(capabilities, "load_session", False))
            mcp_capabilities = getattr(capabilities, "mcp_capabilities", None)
            sendable: list[Any] | None = None
            dropped: list[Any] = []
            if mcp_servers is not None:
                sendable, dropped = split_supported_mcp_servers(mcp_servers, mcp_capabilities)
            if dropped:
                logger.warning("ACP runner %s does not accept http/sse MCP servers; %d left out", runner, len(dropped))
            index = AcpSessionIndex(session_index_path(cwd))
            opened = await resume_or_create_session(
                conn,
                cwd=cwd,
                session_id=await asyncio.to_thread(index.get, thread_id, runner),
                load_supported=load_supported,
                mcp_servers=sendable,
            )
            await asyncio.to_thread(index.put, thread_id, runner, opened.session_id)
            client.current_mode_id = opened.current_mode_id
            # Only what the agent took counts as attached; a refused list may be tried again.
            refused = sendable is not None and opened.mcp_degraded
            return _Conversation(
                thread_id=thread_id,
                runner=runner,
                acp_session_id=opened.session_id,
                cwd=cwd,
                conn=conn,
                process=process,
                client=client,
                exit_stack=exit_stack,
                turn_lock=asyncio.Lock(),
                load_supported=load_supported,
                mcp_key="" if sendable is None else mcp_fingerprint([] if refused else sendable),
                mcp_degraded=opened.mcp_degraded or bool(dropped),
                current_mode_id=opened.current_mode_id,
                available_modes=opened.available_modes,
                default_mode_id=opened.default_mode_id,
                mode_config_id=opened.mode_config_id,
                mcp_capabilities=mcp_capabilities,
                mcp_rejected_key=mcp_fingerprint(sendable) if sendable is not None and refused else "",
                resume_failed=opened.resume_failed,
            )
        except BaseException:
            # Nothing else holds the child yet, so any failure here must close it.
            if process is not None:
                _kill_process_tree(process)
            await exit_stack.aclose()
            raise

    async def _apply_permission_mode(
        self,
        conversation: _Conversation,
        mode: str,
        *,
        session_mode: str = "",
        locale: str = "",
    ) -> str:
        """Switch the agent to the requested session mode, then auto-allow YOLO.

        Returns a user-visible notice when the agent did not take the mode.
        """
        # The agent may have changed mode on its own since the last turn.
        conversation.current_mode_id = conversation.client.current_mode_id or conversation.current_mode_id
        selected, target = select_session_mode(
            list(conversation.available_modes),
            mode,
            session_mode,
            conversation.default_mode_id,
        )
        conversation.client.set_permission_mode(selected)
        explicit = session_mode.strip()
        notice = mode_switch_notice(explicit, locale) if explicit and target != explicit else ""
        if not target or target == conversation.current_mode_id:
            return notice
        try:
            await self._switch_mode(conversation, target)
        except Exception:
            logger.warning(
                "ACP set_session_mode %s failed for %s",
                target,
                conversation.acp_session_id,
                exc_info=True,
            )
            return notice or mode_switch_notice(target, locale)
        conversation.current_mode_id = target
        conversation.client.current_mode_id = target
        return notice

    async def _switch_mode(self, conversation: _Conversation, target: str) -> None:
        if conversation.mode_config_id:
            await conversation.conn.set_config_option(
                config_id=conversation.mode_config_id,
                session_id=conversation.acp_session_id,
                value=target,
            )
            return
        await conversation.conn.set_session_mode(
            session_id=conversation.acp_session_id,
            mode_id=target,
        )

    async def _request_stop(self, conversation: _Conversation) -> None:
        """Tell the agent to stop the running prompt and release its permission requests."""
        if not self._busy(conversation):
            return
        # ACP: every pending permission request is answered ``cancelled`` on cancel.
        conversation.client.cancel_pending_permissions()
        if conversation.cancel_requested:
            return
        conversation.cancel_requested = True
        try:
            await conversation.conn.cancel(session_id=conversation.acp_session_id)
        except Exception:
            logger.debug("ACP session/cancel failed for %s", conversation.acp_session_id, exc_info=True)

    async def _wait_for_prompt_outcome(self, *, conversation: _Conversation) -> dict[str, Any]:
        prompt_task = conversation.prompt_task
        if prompt_task is None:
            raise ACPSessionError("ACP prompt task is missing")
        client = conversation.client
        try:
            while not prompt_task.done():
                permission_task = asyncio.create_task(client.wait_for_permission_request())
                try:
                    await asyncio.wait(
                        {prompt_task, permission_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    await _cancel_task(permission_task)
                pending = client.pending_permission
                if pending is not None and not prompt_task.done():
                    return {
                        "status": "permission_required",
                        "suspended_permission": pending,
                        "event": await client.finish_prompt(),
                        "stop_reason": None,
                        "cwd": conversation.cwd,
                    }
        except asyncio.CancelledError:
            # The caller gave up (stop button, timeout). The agent must be told,
            # or it keeps working and the session stays busy.
            stop = self._spawn(self._request_stop(conversation))
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.shield(stop)
            raise
        finally:
            conversation.last_used = time.monotonic()

        conversation.prompt_task = None
        # The agent is no longer waiting for an answer once the prompt returned.
        client.cancel_pending_permissions()
        finished_event = await client.finish_prompt()
        if prompt_task.cancelled():
            raise ACPSessionError("ACP turn ended because its session was closed")
        error = prompt_task.exception()
        if isinstance(error, ASYNC_DEFENSIVE_OP_ERRORS):
            raise ACPSessionError(str(error)) from error
        if error is not None:
            raise error
        return {
            "status": "completed",
            "event": finished_event,
            "stop_reason": _stop_reason(prompt_task.result()),
            "cwd": conversation.cwd,
        }

    async def _close_conversation(self, conversation: _Conversation) -> None:
        try:
            conversation.client.cancel_pending_permissions()
            prompt_task = conversation.prompt_task
            if prompt_task is not None and not prompt_task.done():
                prompt_task.cancel()
                # ``gather`` reports the cancelled prompt as a result, so it is
                # not mistaken for a cancellation of whoever is closing.
                await asyncio.gather(prompt_task, return_exceptions=True)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    conversation.conn.close_session(session_id=conversation.acp_session_id),
                    timeout=5.0,
                )
        finally:
            _kill_process_tree(conversation.process)
            await conversation.exit_stack.aclose()

    async def _close_many(self, conversations: Sequence[_Conversation]) -> None:
        """Close each session on its own, so one failure does not strand the others."""
        results = await asyncio.gather(
            *(self._close_conversation(conversation) for conversation in conversations),
            return_exceptions=True,
        )
        for conversation, result in zip(conversations, results, strict=True):
            if isinstance(result, BaseException):
                logger.warning("ACP session %s did not close cleanly: %r", conversation.acp_session_id, result)

    @staticmethod
    def _prompt_blocks_to_models(blocks: list[dict[str, Any]]) -> list[Any]:
        from acp.schema import TextContentBlock

        out: list[Any] = []
        for block in blocks:
            if block.get("type") != "text":
                raise ACPConfigurationError("Only text prompt blocks are currently supported")
            out.append(TextContentBlock(type="text", text=str(block.get("text", ""))))
        return out


_services: dict[str, ACPService] = {}


def get_acp_service(service_key: str) -> ACPService | None:
    return _services.get(service_key)


def init_acp_service(service_key: str, config: ACPConfig) -> ACPService:
    previous = _services.get(service_key)
    _services[service_key] = ACPService(config=config)
    if previous is not None:
        _schedule_close(previous)
    return _services[service_key]


def bind_acp_service(service_key: str, service: ACPService) -> ACPService:
    """Register a service its owner created, leaving any other owner's instance open."""
    _services[service_key] = service
    return service


def pop_acp_service(service_key: str, expected: ACPService | None = None) -> ACPService | None:
    """Detach the service for ``service_key`` without closing it yet.

    With ``expected``, nothing is detached when another instance is registered.
    """
    current = _services.get(service_key)
    if current is None or (expected is not None and current is not expected):
        return None
    return _services.pop(service_key)


def close_acp_service(service_key: str, expected: ACPService | None = None) -> None:
    """Close the service for ``service_key``.

    With ``expected``, only that instance is closed: a successor registered
    under the same key is neither detached nor closed.
    """
    previous = pop_acp_service(service_key, expected)
    target = expected if expected is not None else previous
    if target is not None:
        _schedule_close(target)


def _schedule_close(service: ACPService) -> None:
    if not service.has_sessions():
        return
    try:
        running: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    owner = service._loop
    if running is not None and (owner is None or owner is running):
        service._spawn(service.close_all_sessions())
        return
    if owner is not None and owner.is_running():
        # Called from another thread: hand the graceful close to the owning loop.
        asyncio.run_coroutine_threadsafe(service.close_all_sessions(), owner)
        return
    # No loop can drive these transports any more; do not leave the children behind.
    service.kill_all_sessions()


def _shutdown_services() -> None:
    services = list(_services.values())
    _services.clear()
    for service in services:
        # At interpreter exit the owning loop is gone, so a sync kill is all that works.
        service.kill_all_sessions()


atexit.register(_shutdown_services)
