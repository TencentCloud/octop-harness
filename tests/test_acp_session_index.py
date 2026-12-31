"""ACP session ids survive a process restart and resume the same agent session."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from octop_harness.acp.models import ACPSessionError
from octop_harness.acp.session_index import (
    AcpSessionIndex,
    _file_lock,
    collaboration_notice,
    resume_or_create_session,
    session_index_path,
)


def test_index_round_trip_and_forget(tmp_path: Path) -> None:
    index = AcpSessionIndex(session_index_path(str(tmp_path)))
    assert index.get("thread-1", "codebuddy") is None
    index.put("thread-1", "codebuddy", "sess-a")
    index.put("thread-1", "opencode", "sess-b")
    assert index.get("thread-1", "codebuddy") == "sess-a"
    index.forget("thread-1", "codebuddy")
    assert index.get("thread-1", "codebuddy") is None
    assert index.get("thread-1", "opencode") == "sess-b"


class _Conn:
    def __init__(self, *, fail_load: bool = False) -> None:
        self.fail_load = fail_load
        self.loaded: str | None = None
        self.created = False

    async def load_session(self, cwd: str, session_id: str, **_: Any) -> None:
        del cwd
        if self.fail_load:
            raise RuntimeError("gone")
        self.loaded = session_id

    async def new_session(self, cwd: str, **_: Any) -> Any:
        del cwd
        self.created = True

        class _Created:
            session_id = "sess-new"

        return _Created()


@pytest.mark.asyncio
async def test_resume_reuses_saved_session() -> None:
    conn = _Conn()
    opened = await resume_or_create_session(
        conn,
        cwd="/work",
        session_id="sess-old",
        load_supported=True,
    )
    assert opened.session_id == "sess-old"
    assert conn.loaded == "sess-old"
    assert conn.created is False


@pytest.mark.asyncio
async def test_resume_falls_back_when_load_fails() -> None:
    conn = _Conn(fail_load=True)
    opened = await resume_or_create_session(
        conn,
        cwd="/work",
        session_id="sess-old",
        load_supported=True,
    )
    assert opened.session_id == "sess-new"
    assert conn.created is True
    assert opened.resume_failed is True
    assert "could not be restored" in collaboration_notice(
        degraded=False, reopened=False, locale="en", resume_failed=opened.resume_failed
    )


@pytest.mark.asyncio
async def test_resume_creates_when_agent_cannot_load() -> None:
    conn = _Conn()
    opened = await resume_or_create_session(
        conn,
        cwd="/work",
        session_id="sess-old",
        load_supported=False,
    )
    assert opened.session_id == "sess-new"
    assert conn.loaded is None
    assert opened.resume_failed is True

    fresh = await resume_or_create_session(_Conn(), cwd="/work", session_id=None, load_supported=False)
    assert fresh.resume_failed is False


@pytest.mark.asyncio
async def test_new_session_without_id_raises() -> None:
    class _Empty:
        async def new_session(self, cwd: str, **_: Any) -> Any:
            del cwd

            class _Created:
                session_id = ""

            return _Created()

    with pytest.raises(ACPSessionError):
        await resume_or_create_session(_Empty(), cwd="/work", session_id=None, load_supported=False)


def test_damaged_index_is_moved_aside_not_overwritten(tmp_path: Path) -> None:
    path = session_index_path(str(tmp_path))
    path.parent.mkdir(parents=True)
    path.write_text('{"thread-1": {"codebuddy": "sess-a"', encoding="utf-8")
    index = AcpSessionIndex(path)
    assert index.get("thread-1", "codebuddy") is None
    assert path.exists()

    index.put("thread-2", "opencode", "sess-b")
    assert json.loads(path.read_text(encoding="utf-8")) == {"thread-2": {"opencode": "sess-b"}}
    corrupt = path.with_name(path.name + ".corrupt")
    assert corrupt.read_text(encoding="utf-8") == '{"thread-1": {"codebuddy": "sess-a"'


def test_writes_leave_no_temporary_files(tmp_path: Path) -> None:
    index = AcpSessionIndex(session_index_path(str(tmp_path)))
    for number in range(5):
        index.put(f"thread-{number}", "codebuddy", f"sess-{number}")
    index.forget("thread-0", "codebuddy")
    names = sorted(item.name for item in index.path.parent.iterdir())
    assert names == ["acp-sessions.json", "acp-sessions.json.lock"]


def test_concurrent_writers_keep_every_entry(tmp_path: Path) -> None:
    path = session_index_path(str(tmp_path))

    def write(number: int) -> None:
        AcpSessionIndex(path).put(f"thread-{number}", "codebuddy", f"sess-{number}")

    threads = [threading.Thread(target=write, args=(number,)) for number in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert sorted(stored) == sorted(f"thread-{number}" for number in range(12))


def test_update_waits_for_the_file_lock_another_writer_holds(tmp_path: Path) -> None:
    path = session_index_path(str(tmp_path))
    index = AcpSessionIndex(path)
    held = threading.Event()
    release = threading.Event()

    def other_process() -> None:
        # A separate handle on the lock file, which is what another process would hold.
        with _file_lock(path):
            held.set()
            release.wait(timeout=5)

    holder = threading.Thread(target=other_process)
    holder.start()
    assert held.wait(timeout=5)
    writer = threading.Thread(target=index.put, args=("thread-1", "codebuddy", "sess-a"))
    writer.start()
    writer.join(timeout=0.2)
    assert writer.is_alive()
    assert index.get("thread-1", "codebuddy") is None

    release.set()
    holder.join(timeout=5)
    writer.join(timeout=5)
    assert index.get("thread-1", "codebuddy") == "sess-a"
