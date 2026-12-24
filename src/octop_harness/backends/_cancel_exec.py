"""Shared cancellable execution helpers for E2B-compatible sandbox backends."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import os
import signal
import subprocess
from collections.abc import Callable
from typing import Any

from deepagents.backends.protocol import ExecuteResponse

logger = logging.getLogger(__name__)

_KILL_TIMEOUT_S = 5.0


def supports_background_run(commands: Any) -> bool:
    """Return True when ``commands.run`` accepts a ``background`` keyword argument."""
    run = getattr(commands, "run", None)
    if not callable(run):
        return False
    try:
        sig = inspect.signature(run)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "background" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _kill_descendants_command(pid: int) -> str:
    """Pure-POSIX shell command that kills direct children and process group of *pid*."""
    return (
        f"for p in /proc/[0-9]*/stat; do "
        f'[ -r "$p" ] || continue; '
        f'set -- $(cat "$p" 2>/dev/null); '
        f'[ "$4" = "{pid}" ] && kill -9 "$1" 2>/dev/null; '
        f"done; "
        f"kill -9 -- -{pid} 2>/dev/null || true"
    )


def kill_e2b_command(handle: Any, cmd_handle: Any, *, kill_descendants: bool = False) -> None:
    """Best-effort kill of a running E2B-compatible command handle (never raises).

    Note: Do NOT call ``cmd_handle.disconnect()`` from another thread while
    ``cmd_handle.wait()`` is iterating its generator in the worker thread —
    Python raises ``ValueError: generator already executing``. Killing the
    remote process causes ``envd`` to close the stream so ``wait()`` unwinds
    safely in its own thread.
    """
    pid = getattr(cmd_handle, "pid", None)
    if kill_descendants and isinstance(pid, int) and pid > 1:
        commands = getattr(handle, "commands", None)
        run = getattr(commands, "run", None)
        if callable(run):
            with contextlib.suppress(Exception):
                run(_kill_descendants_command(pid), timeout=3)

    kill_fn = getattr(cmd_handle, "kill", None)
    if callable(kill_fn):
        with contextlib.suppress(Exception):
            kill_fn()
        return

    if isinstance(pid, int) and pid > 1:
        commands = getattr(handle, "commands", None)
        cmds_kill = getattr(commands, "kill", None)
        if callable(cmds_kill):
            with contextlib.suppress(Exception):
                cmds_kill(pid)


def _format_e2b_result(result: Any) -> ExecuteResponse:
    stdout = getattr(result, "stdout", "") or ""
    stderr = getattr(result, "stderr", "") or ""
    exit_code = getattr(result, "exit_code", 0)
    output = "\n".join(part.rstrip("\n") for part in (stdout, stderr) if part)
    return ExecuteResponse(output=output, exit_code=int(exit_code), truncated=False)


def _map_e2b_exception(
    exc: Exception,
    timeout_seconds: int,
    *,
    is_timeout_error: Callable[[Exception], bool],
    is_command_exit_error: Callable[[Exception], bool],
) -> ExecuteResponse:
    if is_timeout_error(exc):
        return ExecuteResponse(
            output=f"Command timed out after {timeout_seconds}s",
            exit_code=124,
            truncated=False,
        )
    if is_command_exit_error(exc):
        return _format_e2b_result(exc)
    raise exc


async def _kill_in_thread(handle: Any, cmd_handle: Any, *, kill_descendants: bool) -> None:
    with contextlib.suppress(Exception):
        await asyncio.shield(
            asyncio.wait_for(
                asyncio.to_thread(kill_e2b_command, handle, cmd_handle, kill_descendants=kill_descendants),
                timeout=_KILL_TIMEOUT_S,
            )
        )


async def _drain_and_kill_start(
    start_task: asyncio.Task[Any],
    handle: Any,
    *,
    kill_descendants: bool,
) -> None:
    """Wait briefly for a shielded background start to finish and kill its handle."""
    try:
        cmd_handle = await asyncio.wait_for(asyncio.shield(start_task), timeout=_KILL_TIMEOUT_S)
    except Exception:
        return
    if cmd_handle is not None and callable(getattr(cmd_handle, "wait", None)):
        await _kill_in_thread(handle, cmd_handle, kill_descendants=kill_descendants)


async def _run_e2b_blocking(
    commands: Any,
    command: str,
    timeout_seconds: int,
    *,
    is_timeout_error: Callable[[Exception], bool],
    is_command_exit_error: Callable[[Exception], bool],
) -> ExecuteResponse:
    try:
        result = await asyncio.to_thread(commands.run, command, timeout=timeout_seconds)
    except Exception as exc:
        return _map_e2b_exception(
            exc,
            timeout_seconds,
            is_timeout_error=is_timeout_error,
            is_command_exit_error=is_command_exit_error,
        )
    return _format_e2b_result(result)


async def _start_e2b_background(
    handle: Any,
    command: str,
    timeout_seconds: int,
    *,
    kill_descendants: bool,
) -> Any:
    """Start a background command; shield so cancel can still retrieve and kill its handle."""
    start_task: asyncio.Task[Any] = asyncio.create_task(
        asyncio.to_thread(handle.commands.run, command, background=True, timeout=timeout_seconds)
    )
    start_task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
    try:
        return await asyncio.shield(start_task)
    except asyncio.CancelledError:
        await asyncio.shield(_drain_and_kill_start(start_task, handle, kill_descendants=kill_descendants))
        raise


async def _wait_e2b_handle(
    handle: Any,
    cmd_handle: Any,
    timeout_seconds: int,
    *,
    is_timeout_error: Callable[[Exception], bool],
    is_command_exit_error: Callable[[Exception], bool],
    kill_descendants: bool,
) -> ExecuteResponse:
    wait_fn = getattr(cmd_handle, "wait", None)
    if not callable(wait_fn):
        return _format_e2b_result(cmd_handle)
    wait_task: asyncio.Task[Any] = asyncio.create_task(asyncio.to_thread(wait_fn))
    wait_task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
    try:
        result = await wait_task
    except asyncio.CancelledError:
        await _kill_in_thread(handle, cmd_handle, kill_descendants=kill_descendants)
        raise
    except Exception as exc:
        if is_timeout_error(exc):
            await _kill_in_thread(handle, cmd_handle, kill_descendants=kill_descendants)
        return _map_e2b_exception(
            exc,
            timeout_seconds,
            is_timeout_error=is_timeout_error,
            is_command_exit_error=is_command_exit_error,
        )
    return _format_e2b_result(result)


async def run_e2b_command_async(
    *,
    get_handle: Callable[[], Any],
    command: str,
    timeout_seconds: int,
    can_reconnect: Callable[[], bool],
    is_reconnectable_error: Callable[[Exception], bool],
    reconnect: Callable[[Any], Any],
    is_timeout_error: Callable[[Exception], bool],
    is_command_exit_error: Callable[[Exception], bool],
    kill_descendants: bool = False,
) -> ExecuteResponse:
    """Run a command via E2B ``commands.run`` asynchronously with cancel kill support."""
    reconnected = False
    while True:
        handle = get_handle()
        try:
            if not supports_background_run(handle.commands):
                return await _run_e2b_blocking(
                    handle.commands,
                    command,
                    timeout_seconds,
                    is_timeout_error=is_timeout_error,
                    is_command_exit_error=is_command_exit_error,
                )
            try:
                cmd_handle = await _start_e2b_background(
                    handle,
                    command,
                    timeout_seconds,
                    kill_descendants=kill_descendants,
                )
            except TypeError:
                return await _run_e2b_blocking(
                    handle.commands,
                    command,
                    timeout_seconds,
                    is_timeout_error=is_timeout_error,
                    is_command_exit_error=is_command_exit_error,
                )
            return await _wait_e2b_handle(
                handle,
                cmd_handle,
                timeout_seconds,
                is_timeout_error=is_timeout_error,
                is_command_exit_error=is_command_exit_error,
                kill_descendants=kill_descendants,
            )
        except Exception as exc:
            if not reconnected and can_reconnect() and is_reconnectable_error(exc):
                await asyncio.to_thread(reconnect, handle)
                reconnected = True
                continue
            return _map_e2b_exception(
                exc,
                timeout_seconds,
                is_timeout_error=is_timeout_error,
                is_command_exit_error=is_command_exit_error,
            )


def kill_subprocess_tree(proc: subprocess.Popen[bytes]) -> None:
    """Best-effort terminate a subprocess and its process group, then reap it."""
    if proc.poll() is None:
        if os.name == "nt":
            with contextlib.suppress(Exception):
                proc.kill()
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                with contextlib.suppress(Exception):
                    proc.kill()
    with contextlib.suppress(Exception):
        proc.wait(timeout=2)


async def run_subprocess_cancellable(
    args: str | list[str],
    *,
    shell: bool,
    timeout: float,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run a subprocess in a new session/group and kill the tree on timeout or cancel."""
    popen_kwargs: dict[str, Any] = {
        "shell": shell,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "env": env,
        "cwd": cwd,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True

    proc = await asyncio.to_thread(subprocess.Popen, args, **popen_kwargs)
    try:
        stdout, stderr = await asyncio.to_thread(proc.communicate, timeout=timeout)
    except subprocess.TimeoutExpired:
        await asyncio.to_thread(kill_subprocess_tree, proc)
        raise
    except asyncio.CancelledError:
        with contextlib.suppress(Exception):
            await asyncio.shield(
                asyncio.wait_for(asyncio.to_thread(kill_subprocess_tree, proc), timeout=_KILL_TIMEOUT_S)
            )
        raise
    return subprocess.CompletedProcess(args, proc.returncode, stdout, stderr)
