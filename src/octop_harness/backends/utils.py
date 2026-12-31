"""Backend utility helpers — I/O helpers and workspace path rules."""

from __future__ import annotations

import asyncio
import base64
import binascii
import codecs
import json
import logging
import re
import shutil
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from deepagents.backends.protocol import BackendProtocol

logger = logging.getLogger(__name__)

_DEFAULT_GUEST_WORKSPACE = "/workspace"


def guest_workspace_dir(*, workspace_dir: str | Path | None = None) -> str:
    """Return the in-sandbox workspace root for one expert or project.

    Uses the same ``workspace_dir`` string as local backends when the caller
    supplies one. Sessions, memory, and checkpoints stay on the host at that
    path; the sandbox only mirrors the directory name. Missing values fall
    back to ``/workspace``.
    """
    explicit = str(workspace_dir or "").strip().replace("\\", "/")
    if not explicit:
        return _DEFAULT_GUEST_WORKSPACE
    if ".." in explicit.split("/") or "\x00" in explicit:
        raise ValueError(f"Invalid sandbox workspace: {workspace_dir!r}")
    rooted = explicit if explicit.startswith("/") else f"/{explicit}"
    return rooted.rstrip("/") or _DEFAULT_GUEST_WORKSPACE


BACKEND_CALL_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    AttributeError,
    KeyError,
    json.JSONDecodeError,
    UnicodeDecodeError,
)

DEFENSIVE_OP_ERRORS: tuple[type[BaseException], ...] = (
    *BACKEND_CALL_ERRORS,
    LookupError,
    sqlite3.Error,
    ImportError,
    ModuleNotFoundError,
    TimeoutError,
    ConnectionError,
)

ASYNC_DEFENSIVE_OP_ERRORS: tuple[type[BaseException], ...] = (
    *DEFENSIVE_OP_ERRORS,
    asyncio.CancelledError,
)


def is_complete_storage_path(path: str) -> bool:
    """Return True when *path* is an opaque storage key that must not be anchored.

    Only ``~``-prefixed paths (e.g. ``~/.octop/agents/<id>/SOUL.md``) qualify.
    Root-anchored virtual paths such as ``/SOUL.md`` are **not** complete — they
    are keys under the backend virtual root ``/``.
    """
    return path.startswith("~")


def anchor_at_backend_root(entry: str | Path) -> str:
    """Anchor a root-relative *fragment* at ``/``; pass complete paths through."""
    s = str(entry)
    if is_complete_storage_path(s):
        return s
    if s.startswith("/"):
        return s
    if s.startswith("./"):
        s = s[2:]
    return f"/{s}"


class BackendOperationNotSupportedError(RuntimeError):
    """Raised when the active backend cannot perform delete/move."""

    def __init__(self, operation: str, backend_type: str) -> None:
        self.operation = operation
        self.backend_type = backend_type
        super().__init__(f"{operation} is not supported by backend type {backend_type!r}")


def materialize_storage_path(
    storage_path: str,
    *,
    host_mount: str | Path | None = None,
    backend: object | None = None,
    must_exist: bool = False,
) -> Path | None:
    """Map a backend storage key to a local filesystem path when possible.

    Supply either *host_mount* (explicit local-class backend disk mount) or
    *backend* (duck-typed for ``cwd`` / ``root_dir``).  When both are given,
    *host_mount* wins.  Returns ``None`` when no mount is available, or when
    *must_exist* is True and the path is not an existing file.

    This is an escape hatch for channel adapters and admin tooling — normal L1
    I/O should go through :class:`~octop_harness.backends.workspace.BackendWorkspace`.
    """
    mount: Path | None
    if host_mount is not None:
        mount = Path(host_mount).expanduser()
    elif backend is not None:
        mount_raw = getattr(backend, "root_dir", None) or getattr(backend, "cwd", None)
        if mount_raw is None:
            return None
        mount = Path(str(mount_raw)).expanduser()
    else:
        msg = "materialize_storage_path requires host_mount or backend"
        raise ValueError(msg)

    if is_complete_storage_path(storage_path):
        candidate = Path(storage_path).expanduser()
    else:
        candidate = mount / storage_path.lstrip("/")

    if must_exist and not candidate.is_file():
        return None
    return candidate


def backend_write_force(backend: BackendProtocol, path: str, content: str) -> None:
    """Write *content* to *path*, overwriting if the file already exists.

    The standard deepagents ``backend.write()`` refuses to overwrite an
    existing file (a guardrail for LLM-driven writes). This helper falls
    back to a full-content ``edit()`` when the file already exists.
    """
    write_result = backend.write(path, content)
    if write_result.error is None:
        return

    # File likely exists — read it and replace via edit.
    read_result = backend.read(path, offset=0, limit=10_000_000)
    if read_result.error is not None:
        raise OSError(
            f"backend_write_force failed for {path!r}: write={write_result.error}, read={read_result.error}",
        )

    file_data = read_result.file_data
    existing = file_data.get("content", "") if file_data is not None else ""
    if existing == content:
        return  # No-op: content unchanged.

    edit_result = backend.edit(path, existing, content, replace_all=False)
    if edit_result.error is not None:
        raise OSError(
            f"backend_write_force edit failed for {path!r}: {edit_result.error}",
        )


def relative_virtual_path(child: str, prefix: str) -> str | None:
    """Return the path of *child* relative to virtual directory *prefix*, or ``None``."""
    child_v = anchor_at_backend_root(child)
    prefix_v = anchor_at_backend_root(prefix).rstrip("/")
    if child_v == prefix_v:
        return ""
    needle = f"{prefix_v}/"
    if child_v.startswith(needle):
        return child_v[len(needle) :]
    return None


try:
    from deepagents.backends import FilesystemBackend, LocalShellBackend

    _LOCAL_BACKEND_TYPES: tuple[type, ...] = (FilesystemBackend, LocalShellBackend)
except ImportError:  # pragma: no cover
    _LOCAL_BACKEND_TYPES = ()


def is_local_class_backend(backend: object) -> bool:
    """Return True for filesystem / local_shell backends backed by a host mount."""
    if _LOCAL_BACKEND_TYPES:
        return isinstance(backend, _LOCAL_BACKEND_TYPES)
    return type(backend).__name__ in ("FilesystemBackend", "LocalShellBackend")


def delete_local_path(path: Path) -> None:
    """Remove a file or directory tree at *path* (must exist)."""
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def mkdir_local_path(path: Path) -> None:
    """Create a directory at *path* (``parents=True``, ``exist_ok=True``)."""
    if path.exists() and not path.is_dir():
        msg = f"cannot mkdir {path}: path exists as file"
        raise FileExistsError(msg)
    path.mkdir(parents=True, exist_ok=True)


def move_local_path(src: Path, dest: Path) -> None:
    """Move *src* to *dest* on the local filesystem."""
    if dest.exists():
        msg = f"destination already exists: {dest}"
        raise FileExistsError(msg)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dest))


def backend_file_exists(backend: BackendProtocol, path: str) -> bool:
    """Check whether *path* exists in the backend (without raising)."""
    try:
        result = backend.read(path, offset=0, limit=1)
    except BACKEND_CALL_ERRORS:
        return False
    return result.error is None and result.file_data is not None


def backend_file_exists_strict(backend: BackendProtocol, path: str) -> bool | None:
    """Tri-state existence probe: ``True``/``False``, or ``None`` when the
    backend probe itself failed. Fail-closed callers must treat ``None`` as
    "cannot snapshot", never as "absent"."""
    try:
        result = backend.read(path, offset=0, limit=1)
    except BACKEND_CALL_ERRORS:
        return None
    if result.error is not None:
        # Strip the embedded path first: error text embeds it, so a path
        # containing "file" must not pair with an unrelated "not found"
        # ("host not found") into a false-positive absence. Sandbox backends
        # use the file_not_found sentinel instead of the human phrasing.
        detail = str(result.error).lower().replace(str(path).lower(), "")
        if "file_not_found" in detail or re.search(r"\bfiles?\b[^\n]*\bnot found\b", detail):
            return False
        return None
    return result.file_data is not None


SANDBOX_READ_CHUNK_BYTES = 48 * 1024
MAX_REMOTE_READ_BYTES = 64 * 1024 * 1024

_SANDBOX_STAT_TEMPLATE = """python3 -c "
import base64, json, os, stat as _stat, sys
path = base64.b64decode('{path_b64}').decode('utf-8')
try:
    st = os.stat(path)
    is_dir = _stat.S_ISDIR(st.st_mode)
    is_reg = _stat.S_ISREG(st.st_mode)
    if not is_dir and not is_reg:
        print(json.dumps({{'error': 'not_a_file'}}))
        sys.exit(0)
    print(json.dumps({{'size': 0 if is_dir else int(st.st_size), 'is_dir': is_dir, 'mtime': float(st.st_mtime)}}))
except FileNotFoundError:
    print(json.dumps({{'error': 'file_not_found'}}))
except PermissionError:
    print(json.dumps({{'error': 'permission_denied'}}))
except OSError as exc:
    print(json.dumps({{'error': str(exc)}}))
" 2>&1"""

_SANDBOX_READ_RANGE_TEMPLATE = """python3 -c "
import base64, json, os, stat as _stat, sys
path = base64.b64decode('{path_b64}').decode('utf-8')
offset = {offset}
max_bytes = {max_bytes}
try:
    st = os.stat(path)
    if not _stat.S_ISREG(st.st_mode):
        print(json.dumps({{'error': 'not_a_file'}}))
        sys.exit(0)
    with open(path, 'rb') as f:
        if offset > 0:
            f.seek(offset)
        raw = f.read(max_bytes) if max_bytes > 0 else b''
    print(json.dumps({{
        'b64': base64.b64encode(raw).decode('ascii'),
        'eof': offset + len(raw) >= st.st_size,
        'size': int(st.st_size),
    }}))
except FileNotFoundError:
    print(json.dumps({{'error': 'file_not_found'}}))
except PermissionError:
    print(json.dumps({{'error': 'permission_denied'}}))
except OSError as exc:
    print(json.dumps({{'error': str(exc)}}))
" 2>&1"""


def _parse_sandbox_json(output: str) -> dict[str, Any] | None:
    text = (output or "").strip()
    if not text:
        return None
    for candidate in (text, *reversed(text.splitlines())):
        stripped = candidate.strip()
        if not stripped.startswith("{"):
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _resolve_sandbox_chunk_size(chunk_bytes: int | None) -> int:
    if chunk_bytes is None:
        return SANDBOX_READ_CHUNK_BYTES
    return max(4096, min(int(chunk_bytes), SANDBOX_READ_CHUNK_BYTES))


def _sandbox_exec_read_chunk(backend: Any, path_b64: str, offset: int, max_bytes: int) -> tuple[bytes, bool] | None:
    cmd = _SANDBOX_READ_RANGE_TEMPLATE.format(
        path_b64=path_b64,
        offset=offset,
        max_bytes=max_bytes,
    )
    result = backend.execute(cmd)
    if getattr(result, "exit_code", 0) not in (0, None):
        return None
    payload = _parse_sandbox_json(str(getattr(result, "output", "") or ""))
    if payload is None or "error" in payload:
        return None
    b64 = payload.get("b64")
    if not isinstance(b64, str):
        return None
    try:
        raw = base64.b64decode(b64)
    except (ValueError, binascii.Error):
        return None
    return raw, bool(payload.get("eof", False))


def sandbox_stat_file(backend: Any, path: str) -> dict[str, Any] | None:
    """Probe exact byte size, directory flag, and mtime inside a sandbox via ``execute()``."""
    path_b64 = base64.b64encode(path.encode("utf-8")).decode("ascii")
    result = backend.execute(_SANDBOX_STAT_TEMPLATE.format(path_b64=path_b64))
    if getattr(result, "exit_code", 0) not in (0, None):
        return None
    payload = _parse_sandbox_json(str(getattr(result, "output", "") or ""))
    if payload is None or "error" in payload:
        return None
    is_dir = bool(payload.get("is_dir", False))
    raw_size = payload.get("size")
    size = (
        0
        if is_dir
        else (int(raw_size) if isinstance(raw_size, int) and not isinstance(raw_size, bool) and raw_size >= 0 else None)
    )
    out: dict[str, Any] = {"size": size, "is_dir": is_dir}
    raw_mtime = payload.get("mtime")
    if isinstance(raw_mtime, (int, float)) and not isinstance(raw_mtime, bool):
        out["mtime"] = float(raw_mtime)
    return out


def sandbox_read_bytes_range(
    backend: Any,
    path: str,
    *,
    offset: int = 0,
    max_bytes: int,
    chunk_bytes: int | None = None,
) -> bytes | None:
    """Read at most *max_bytes* bytes starting at *offset* from a sandbox file."""
    pos = max(0, int(offset))
    remaining = max(0, int(max_bytes))
    path_b64 = base64.b64encode(path.encode("utf-8")).decode("ascii")
    if remaining == 0:
        probe = _sandbox_exec_read_chunk(backend, path_b64, pos, 0)
        return b"" if probe is not None else None
    step_cap = _resolve_sandbox_chunk_size(chunk_bytes)
    chunks: list[bytes] = []
    while remaining > 0:
        chunk_result = _sandbox_exec_read_chunk(backend, path_b64, pos, min(remaining, step_cap))
        if chunk_result is None:
            return None
        raw, eof = chunk_result
        chunks.append(raw)
        pos += len(raw)
        remaining -= len(raw)
        if eof or not raw:
            break
    return b"".join(chunks)


def sandbox_read_text_bounded(
    backend: Any,
    path: str,
    *,
    limit: int = 10_000_000,
    chunk_bytes: int | None = None,
) -> str | None:
    """Read up to *limit* UTF-8 characters from a sandbox file without full-file loads.

    Never invokes ``BaseSandbox.read()`` / ``_READ_COMMAND_TEMPLATE``, so empty
    files return ``""`` (never a system reminder) and binary files fail fast on
    the first bounded chunk.
    """
    char_limit = max(0, int(limit))
    path_b64 = base64.b64encode(path.encode("utf-8")).decode("ascii")
    if char_limit == 0:
        probe = _sandbox_exec_read_chunk(backend, path_b64, 0, 0)
        return "" if probe is not None else None

    byte_budget = min(char_limit * 4, MAX_REMOTE_READ_BYTES)
    step_cap = _resolve_sandbox_chunk_size(chunk_bytes)
    decoder = codecs.getincrementaldecoder("utf-8")()
    parts: list[str] = []
    decoded_len = 0
    pos = 0
    remaining = byte_budget

    while remaining > 0 and decoded_len < char_limit:
        chunk_result = _sandbox_exec_read_chunk(backend, path_b64, pos, min(remaining, step_cap))
        if chunk_result is None:
            return None
        raw, eof = chunk_result
        try:
            piece = decoder.decode(raw, final=eof)
        except UnicodeDecodeError:
            return None
        if piece:
            parts.append(piece)
            decoded_len += len(piece)
        pos += len(raw)
        remaining -= len(raw)
        if eof or not raw:
            break

    text = "".join(parts)
    return text if len(text) <= char_limit else text[:char_limit]


__all__ = [
    "ASYNC_DEFENSIVE_OP_ERRORS",
    "BACKEND_CALL_ERRORS",
    "DEFENSIVE_OP_ERRORS",
    "MAX_REMOTE_READ_BYTES",
    "SANDBOX_READ_CHUNK_BYTES",
    "BackendOperationNotSupportedError",
    "anchor_at_backend_root",
    "backend_file_exists",
    "backend_file_exists_strict",
    "backend_write_force",
    "delete_local_path",
    "guest_workspace_dir",
    "is_complete_storage_path",
    "is_local_class_backend",
    "materialize_storage_path",
    "mkdir_local_path",
    "move_local_path",
    "relative_virtual_path",
    "sandbox_read_bytes_range",
    "sandbox_read_text_bounded",
    "sandbox_stat_file",
]
