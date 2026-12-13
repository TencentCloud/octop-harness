"""Timeout behavior for the host ``local_shell`` backend."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from octop_harness.backends.local_shell import HarnessLocalShellBackend


def test_timeout_terminates_process_tree(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A timeout must reap the whole process group, not just the direct child."""
    backend = HarnessLocalShellBackend.__new__(HarnessLocalShellBackend)
    backend._env = {}
    backend._workspace_dir = None
    backend.cwd = str(tmp_path)
    backend._default_timeout = 30
    backend._max_output_bytes = 1_000_000

    class FakeProc:
        pid = 4242
        returncode = -9

        def __init__(self) -> None:
            self.calls = 0

        def communicate(self, timeout: int | None = None) -> tuple[bytes, bytes]:
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired(cmd="sleep 300", timeout=timeout)
            return b"", b""

    fake = FakeProc()
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: fake)
    terminated: list[FakeProc] = []
    monkeypatch.setattr(
        "octop_harness.backends.local_shell._terminate_process_tree",
        lambda proc: terminated.append(proc),
    )

    resp = backend._execute_on_host("sleep 300", timeout=1)

    assert resp.exit_code == 124
    assert "timed out" in resp.output.lower()
    assert terminated == [fake]


@pytest.mark.skipif(sys.platform != "linux", reason="process-group semantics are POSIX-only")
def test_timeout_kills_grandchild_processes(tmp_path: Path) -> None:
    """A timed-out command must not leave background grandchildren running."""
    backend = HarnessLocalShellBackend(
        root_dir=tmp_path,
        virtual_mode=False,
        inherit_env=True,
    )
    marker = tmp_path / "grandchild.pid"
    command = f"sleep 300 & echo $! > {marker}; exec sleep 300"

    resp = backend.execute(command, timeout=1)

    assert resp.exit_code == 124
    pid = int(marker.read_text(encoding="utf-8").strip())
    # killpg orphans the grandchild; PID 1 reaps it asynchronously, so poll
    # briefly until the pid is gone instead of asserting a single instant.
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail(f"grandchild {pid} still alive after timeout")
