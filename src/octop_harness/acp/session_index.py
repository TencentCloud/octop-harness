"""Persist the ACP session id for one chat thread so a later process can resume it."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from octop_harness.acp.models import ACPSessionError
from octop_harness.acp.permission_mode import mode_config_id, mode_state

logger = logging.getLogger(__name__)

_INDEX_LOCKS: dict[str, threading.Lock] = {}
_INDEX_LOCKS_GUARD = threading.Lock()
_FILE_LOCK_TIMEOUT_SECONDS = 30.0


def _index_lock(path: Path) -> threading.Lock:
    """Serialize read-modify-write of one index inside this process."""
    key = str(path)
    with _INDEX_LOCKS_GUARD:
        lock = _INDEX_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _INDEX_LOCKS[key] = lock
        return lock


if sys.platform == "win32":
    import msvcrt

    def _lock_handle(handle: IO[bytes]) -> None:
        deadline = time.monotonic() + _FILE_LOCK_TIMEOUT_SECONDS
        while True:
            handle.seek(0)
            try:
                # Non-blocking, retried here: ``LK_LOCK`` gives up after ten seconds on its own.
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)

    def _unlock_handle(handle: IO[bytes]) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock_handle(handle: IO[bytes]) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)

    def _unlock_handle(handle: IO[bytes]) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """Hold an OS lock so another process cannot interleave its own update."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a+b") as handle:
        _lock_handle(handle)
        try:
            yield
        finally:
            _unlock_handle(handle)


class _IndexUnreadableError(Exception):
    """The index exists but could not be read; updating it would drop its entries."""


class AcpSessionIndex:
    """Map ``(thread, runner)`` to the ACP session id inside a workspace."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def get(self, thread_id: str, runner: str) -> str | None:
        try:
            entry = self._read().get(thread_id)
        except _IndexUnreadableError:
            return None
        if not isinstance(entry, dict):
            return None
        raw = entry.get(runner)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        return None

    def put(self, thread_id: str, runner: str, session_id: str) -> None:
        with self._exclusive() as data:
            if data is None:
                return
            entry = data.get(thread_id)
            if not isinstance(entry, dict):
                entry = {}
            entry[runner] = session_id
            data[thread_id] = entry
            self._write(data)

    def forget(self, thread_id: str, runner: str) -> None:
        with self._exclusive() as data:
            if data is None:
                return
            entry = data.get(thread_id)
            if not isinstance(entry, dict) or runner not in entry:
                return
            entry.pop(runner, None)
            if entry:
                data[thread_id] = entry
            else:
                data.pop(thread_id, None)
            self._write(data)

    @contextlib.contextmanager
    def _exclusive(self) -> Iterator[dict[str, Any] | None]:
        """Yield the current entries under both locks, or None when they cannot be read."""
        with _index_lock(self.path), _file_lock(self.path):
            data: dict[str, Any] | None
            try:
                data = self._read(quarantine=True)
            except _IndexUnreadableError:
                logger.warning("ACP session index unreadable, left untouched: %s", self.path, exc_info=True)
                data = None
            yield data

    def _read(self, *, quarantine: bool = False) -> dict[str, Any]:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        except OSError as exc:
            raise _IndexUnreadableError(str(exc)) from exc
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            return parsed
        if quarantine:
            self._move_aside()
        else:
            logger.warning("ACP session index is not a JSON object: %s", self.path)
        return {}

    def _move_aside(self) -> None:
        """Keep a damaged index for inspection instead of writing over it."""
        corrupt = self.path.with_name(self.path.name + ".corrupt")
        try:
            os.replace(self.path, corrupt)
        except OSError as exc:
            raise _IndexUnreadableError(str(exc)) from exc
        logger.warning("ACP session index was damaged and moved to %s", corrupt)

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # A unique name, so two writers never share one temporary file.
        descriptor, name = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".", suffix=".tmp")
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(data, ensure_ascii=False, indent=2))
            os.replace(temporary, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                temporary.unlink()
            raise


def session_index_path(cwd: str) -> Path:
    return Path(cwd).expanduser() / ".octop" / "acp-sessions.json"


@dataclass(frozen=True)
class OpenedSession:
    session_id: str
    mcp_degraded: bool = False
    current_mode_id: str | None = None
    available_modes: tuple[Any, ...] = ()
    default_mode_id: str | None = None
    # The saved session could not be loaded and a new one took its place.
    resume_failed: bool = False
    # Set when the mode is a ``mode`` config option rather than a session mode.
    mode_config_id: str | None = None


def collaboration_notice(*, degraded: bool, reopened: bool, locale: str, resume_failed: bool = False) -> str:
    """One user-visible line when collaboration tools were dropped or the session restarted."""
    if not degraded and not reopened and not resume_failed:
        return ""
    chinese = locale.lower().startswith("zh")
    parts: list[str] = []
    if reopened:
        parts.append(
            "协作工具有变化, 外部智能体的当前会话已重新开始."
            if chinese
            else "Collaboration tools changed, so this external agent's session started over."
        )
    if resume_failed:
        parts.append(
            "外部智能体之前的会话无法恢复, 已开始新的会话, 它不记得之前的对话."
            if chinese
            else (
                "The external agent's earlier session could not be restored, "
                "so a new one started without the previous conversation."
            )
        )
    if degraded:
        parts.append(
            "外部智能体没有接上这次的协作工具, 连接器、知识库和专家调用暂不可用."
            if chinese
            else (
                "This agent did not accept the collaboration tools, "
                "so connectors, knowledge, and expert calls are unavailable."
            )
        )
    return "\n".join(parts)


def _opened(session_id: str, response: Any, *, degraded: bool, resume_failed: bool = False) -> OpenedSession:
    current, available, default = mode_state(response)
    return OpenedSession(
        session_id,
        mcp_degraded=degraded,
        current_mode_id=current,
        available_modes=tuple(available),
        default_mode_id=default,
        resume_failed=resume_failed,
        mode_config_id=mode_config_id(response),
    )


async def _load_session(conn: Any, *, cwd: str, session_id: str, attached: list[Any] | None) -> OpenedSession | None:
    """Load ``session_id``. A rejected server list is retried without it before giving up."""
    attempts: list[tuple[dict[str, Any], bool]] = [({} if attached is None else {"mcp_servers": attached}, False)]
    if attached is None:
        # ``mcpServers`` is required by the ACP schema; strict agents reject its absence.
        attempts.append(({"mcp_servers": []}, False))
    elif attached:
        attempts.append(({"mcp_servers": []}, True))
    for kwargs, degraded in attempts:
        try:
            loaded = await conn.load_session(cwd=cwd, session_id=session_id, **kwargs)
        except Exception:
            logger.warning(
                "ACP load_session failed for %s%s",
                session_id,
                " without MCP servers" if degraded else "",
                exc_info=True,
            )
            continue
        logger.info("ACP resumed session %s", session_id)
        return _opened(session_id, loaded, degraded=degraded)
    return None


async def resume_or_create_session(
    conn: Any,
    *,
    cwd: str,
    session_id: str | None,
    load_supported: bool,
    mcp_servers: Sequence[Any] | None = None,
) -> OpenedSession:
    """Reuse ``session_id`` when the agent can load it; otherwise open a new one.

    ``mcp_servers`` is the ACP server list for this session. ``None`` leaves the
    agent's own servers alone. When the agent rejects the list, the session opens
    once without it and ``mcp_degraded`` is set. ``resume_failed`` is set when a
    saved session exists but a new one had to replace it.
    """
    attached = None if mcp_servers is None else list(mcp_servers)
    if session_id and load_supported:
        resumed = await _load_session(conn, cwd=cwd, session_id=session_id, attached=attached)
        if resumed is not None:
            return resumed
    # Either the load failed or the agent cannot load at all: the earlier conversation is gone.
    resume_failed = bool(session_id)
    if resume_failed:
        logger.warning("ACP session %s could not be resumed; opening a new session", session_id)
    degraded = False
    try:
        kwargs = {} if attached is None else {"mcp_servers": attached}
        created = await conn.new_session(cwd=cwd, **kwargs)
    except Exception:
        if attached is None:
            # Strict agents reject a request that omits the required ``mcpServers``: retry once with [].
            created = await conn.new_session(cwd=cwd, mcp_servers=[])
            logger.warning(
                "ACP new_session was rejected because mcpServers was omitted; retried with an explicit empty list",
                exc_info=True,
            )
        elif not attached:
            raise
        else:
            logger.warning("ACP new_session rejected MCP servers; opening the session without them", exc_info=True)
            created = await conn.new_session(cwd=cwd, mcp_servers=[])
            degraded = True
    new_id = str(getattr(created, "session_id", "") or "").strip()
    if not new_id:
        raise ACPSessionError("ACP new_session returned no session id")
    return _opened(new_id, created, degraded=degraded, resume_failed=resume_failed)
