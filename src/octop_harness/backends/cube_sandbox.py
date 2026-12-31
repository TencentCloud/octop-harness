"""CubeSandbox shell and virtual filesystem backend for Deep Agents."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import importlib
import ipaddress
import json
import os
import shlex
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import PurePosixPath
from typing import Any, cast
from urllib.parse import urlsplit

from deepagents.backends.protocol import (
    FILE_NOT_FOUND,
    INVALID_PATH,
    IS_DIRECTORY,
    PERMISSION_DENIED,
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
)
from deepagents.backends.sandbox import BaseSandbox

from octop_harness.backends.utils import (
    guest_workspace_dir,
    sandbox_read_bytes_range,
    sandbox_read_text_bounded,
    sandbox_stat_file,
)


def _load_sdk(preferred: str | None) -> Any:
    if preferred not in (None, "cubesandbox", "e2b"):
        raise ValueError("sdk must be 'cubesandbox' or 'e2b'")
    for name in (preferred,) if preferred else ("cubesandbox", "e2b"):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise
    raise ImportError("Install octop-harness[cubesandbox] or octop-harness[cubesandbox-native].")


def _proxy_ip_from_url(url: str | None) -> str | None:
    """Return an IP that can bypass ``*.cube.app`` DNS for *url*, if any."""
    if not url:
        return None
    host = urlsplit(url.strip()).hostname
    if not host:
        return None
    if host == "localhost":
        return "127.0.0.1"
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return None
    return host


def _virtual_path(path: str) -> PurePosixPath:
    parsed = PurePosixPath(path)
    if parsed.anchor != "/" or ".." in parsed.parts or "\x00" in path or "\\" in path:
        raise ValueError(f"Invalid sandbox path: {path!r}")
    return parsed


class CubeSandboxMissingError(LookupError):
    """No remote sandbox matches the requested Octop workspace."""


class CubeSandbox(BaseSandbox):
    """Run commands and file operations in a CubeSandbox sandbox.

    The native SDK takes precedence when installed. Each backend receives its
    own connection settings. Closing the backend releases the local handle.

    Agent files live under :attr:`sandbox_workspace_dir`. Pass the same
    ``workspace_dir`` used by local backends so each expert keeps an independent
    guest tree; omitted values fall back to ``/workspace``. The directory is
    created when the sandbox is attached. Virtual paths such as
    ``/inbound/note.txt`` are written there, and ``execute`` uses that directory
    as its working directory. Object-storage backup archives the same tree.
    """

    sandbox_fs = True
    virtual_mode = True

    def __init__(
        self,
        *,
        template: str | None = None,
        api_url: str | None = None,
        api_key: str | None = None,
        sandbox_domain: str | None = None,
        proxy_node_ip: str | None = None,
        timeout: int = 300,
        command_timeout: int = 120,
        sdk: str | None = None,
        sandbox: Any | None = None,
        octop_user: str | None = None,
        octop_agent: str | None = None,
        octop_scope: str = "agent",
        lock_dsn: str | None = None,
        sandbox_id: str | None = None,
        restore_workspace: Callable[[CubeSandbox], None] | None = None,
        workspace_backup: Any | None = None,
        workspace_dir: str | None = None,
        reuse_only: bool = False,
    ) -> None:
        if timeout <= 0 or command_timeout <= 0:
            raise ValueError("Sandbox and command timeouts must be positive")
        self._sdk = _load_sdk(sdk) if sandbox is None else None
        self._command_timeout = command_timeout
        if octop_scope not in {"agent", "user"}:
            raise ValueError("octop_scope must be 'agent' or 'user'")
        if bool(octop_user) != bool(octop_agent):
            raise ValueError("octop_user and octop_agent must be configured together")
        self._guest_workspace = guest_workspace_dir(workspace_dir=workspace_dir)
        if workspace_backup is not None:
            if restore_workspace is not None:
                raise ValueError("Pass either restore_workspace or workspace_backup, not both")
            if not (octop_user and octop_agent):
                raise ValueError("workspace_backup requires managed sandbox metadata (octop_user and octop_agent)")
            restore_workspace = workspace_backup.restore
        self._workspace_backup = workspace_backup
        self._connection = self._connection_options(api_url, api_key, sandbox_domain, proxy_node_ip)
        if sandbox is not None:
            self._attach(sandbox)
        elif octop_user and octop_agent:
            metadata = {"octop_user": octop_user, "octop_agent": octop_agent, "octop_scope": octop_scope}
            bound_id = str(sandbox_id).strip() if sandbox_id else None
            self._attach_managed(template, timeout, metadata, lock_dsn, restore_workspace, reuse_only, bound_id)
        else:
            if restore_workspace is not None or reuse_only or sandbox_id:
                raise ValueError("Workspace restoration, reuse, and sandbox_id require managed sandbox metadata")
            self._attach_created(self._create(template, timeout, None))

    def _connection_options(
        self,
        api_url: str | None,
        api_key: str | None,
        sandbox_domain: str | None,
        proxy_node_ip: str | None,
    ) -> dict[str, Any]:
        if self._sdk is None:
            return {}
        endpoint = api_url or os.environ.get("CUBE_API_URL") or os.environ.get("E2B_API_URL")
        options = {"api_url": endpoint, "api_key": api_key}
        connection = {name: value for name, value in options.items() if value is not None}
        if self._sdk.__name__ == "cubesandbox":
            # The native SDK documents CUBE_PROXY_NODE_IP; honour it so a host
            # reached over a tunnel needs no per-agent spec keys. When the API
            # URL is already an IP, reuse it so *.cube.app does not need DNS.
            proxy_node_ip = (
                proxy_node_ip
                or os.environ.get("CUBE_PROXY_NODE_IP")
                or _proxy_ip_from_url(os.environ.get("E2B_SANDBOX_URL"))
                or _proxy_ip_from_url(endpoint)
            )
            if sandbox_domain is not None:
                connection["sandbox_domain"] = sandbox_domain
            if proxy_node_ip is not None:
                connection["proxy_node_ip"] = proxy_node_ip
            return {"config": self._sdk.Config(**connection)}
        if not endpoint:
            raise ValueError("Set api_url, CUBE_API_URL or E2B_API_URL to the CubeSandbox endpoint")
        if proxy_node_ip is not None:
            raise ValueError("proxy_node_ip requires the native CubeSandbox SDK")
        if sandbox_domain is not None:
            connection["domain"] = sandbox_domain
        return connection

    def _attach_managed(
        self,
        template: str | None,
        timeout: int,
        metadata: dict[str, str],
        lock_dsn: str | None,
        restore_workspace: Callable[[CubeSandbox], None] | None,
        reuse_only: bool,
        sandbox_id: str | None,
    ) -> None:
        dsn = (lock_dsn or os.environ.get("OCTOP_CUBESANDBOX_LOCK_DSN") or "").strip() or None
        identity = dict(metadata)
        if metadata["octop_scope"] == "user":
            del identity["octop_agent"]
        with _managed_lock(dsn, identity):
            sandbox = self._connect_bound(sandbox_id, identity) if sandbox_id else None
            if sandbox is None:
                sandbox = self._connect_existing(identity)
            if sandbox is not None:
                self._attach(sandbox)
                return
            if reuse_only:
                raise CubeSandboxMissingError("No CubeSandbox exists for this Octop workspace")
            self._attach_created(self._create(template, timeout, metadata))
            if restore_workspace is not None:
                try:
                    restore_workspace(self)
                except Exception:
                    self.destroy()
                    raise

    def _attach(self, sandbox: Any) -> None:
        self._sandbox: Any = sandbox
        self._id = str(sandbox.sandbox_id)
        self._kill = sandbox.kill
        self._ensure_workspace_dir()

    def _attach_created(self, sandbox: Any) -> None:
        """Attach a sandbox this process just created, and kill it if attach fails."""
        try:
            self._attach(sandbox)
        except Exception:
            killer = getattr(sandbox, "kill", None)
            if callable(killer):
                with contextlib.suppress(Exception):
                    killer()
            closer = getattr(sandbox, "close", None)
            if callable(closer):
                with contextlib.suppress(Exception):
                    closer()
            raise

    def _ensure_workspace_dir(self) -> None:
        """Create the guest workspace directory. Does not depend on it already existing."""
        root = shlex.quote(self.sandbox_workspace_dir)
        result = self._run(f"mkdir -p -- {root}")
        if result.exit_code != 0:
            raise OSError(result.output or f"failed to create {self.sandbox_workspace_dir}")

    def _create(self, template: str | None, timeout: int, metadata: dict[str, str] | None) -> Any:
        assert self._sdk is not None
        return self._sdk.Sandbox.create(
            template=template,
            timeout=timeout,
            metadata=metadata,
            lifecycle={"on_timeout": "pause", "auto_resume": True},
            **self._connection,
        )

    def _connect_bound(self, sandbox_id: str, identity: dict[str, str]) -> Any:
        """Reconnect by persisted ID and reject a sandbox that belongs to someone else."""
        assert self._sdk is not None
        try:
            sandbox = self._sdk.Sandbox.connect(sandbox_id, **self._connection)
        except Exception as exc:
            if not self._sdk_error(exc, "SandboxNotFoundError", "SandboxNotFoundException"):
                raise
            return None
        metadata = self._sandbox_metadata(sandbox)
        if metadata and not all(metadata.get(key) == value for key, value in identity.items()):
            closer = getattr(sandbox, "close", None)
            if callable(closer):
                closer()
            raise RuntimeError("CubeSandbox id does not match this Octop workspace")
        return sandbox

    def _sandbox_metadata(self, sandbox: Any) -> dict[str, str]:
        getter = getattr(sandbox, "get_info", None)
        if not callable(getter):
            return {}
        info = getter()
        raw = info.get("metadata") if isinstance(info, dict) else getattr(info, "metadata", None)
        if not isinstance(raw, dict):
            return {}
        return {str(key): str(value) for key, value in raw.items()}

    def _connect_existing(self, identity: dict[str, str]) -> Any:
        assert self._sdk is not None
        sandbox_cls = self._sdk.Sandbox
        if self._sdk.__name__ == "cubesandbox":
            # The v2 view includes paused sandboxes and paginates across the fleet.
            candidates = [
                item["sandboxID"]
                for item in sandbox_cls.list_v2(**self._connection)
                if all((item.get("metadata") or {}).get(key) == value for key, value in identity.items())
            ]
        else:
            pager = sandbox_cls.list(query=self._sdk.SandboxQuery(metadata=identity), **self._connection)
            candidates = []
            while pager.has_next:
                candidates.extend(
                    item.sandbox_id
                    for item in pager.next_items()
                    if all((item.metadata or {}).get(key) == value for key, value in identity.items())
                )
        if len(candidates) > 1:
            raise RuntimeError("Multiple CubeSandbox instances match this Octop workspace")
        if not candidates:
            return None
        try:
            return sandbox_cls.connect(candidates[0], **self._connection)
        except Exception as exc:
            # Authorization, transport and busy errors must not cause a duplicate.
            if not self._sdk_error(exc, "SandboxNotFoundError", "SandboxNotFoundException"):
                raise
            return None

    @property
    def sandbox_workspace_dir(self) -> str:
        """Return the persistent workspace path inside the guest."""
        return self._workspace_backup.sandbox_dir if self._workspace_backup is not None else self._guest_workspace

    @property
    def id(self) -> str:
        """Return the stable ID of the remote sandbox."""
        return self._id

    def _handle(self) -> Any:
        if self._sandbox is None:
            raise RuntimeError("CubeSandbox handle is closed")
        return self._sandbox

    def _sdk_error(self, exc: Exception, *names: str) -> bool:
        return self._sdk is not None and any(
            isinstance(exc, error_type)
            for name in names
            if isinstance(error_type := getattr(self._sdk, name, None), type)
        )

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Run a shell command in the guest workspace and preserve its status."""
        root = shlex.quote(self.sandbox_workspace_dir)
        return self._run(f"cd -- {root} || exit $?\n{command}", timeout=timeout)

    def _run(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Run a command without changing the working directory."""
        seconds = self._command_timeout if timeout is None else timeout
        try:
            result = self._handle().commands.run(command, timeout=seconds)
        except Exception as exc:
            if (
                isinstance(exc, TimeoutError)
                or self._sdk_error(exc, "TimeoutException")
                or (self._sdk is not None and self._sdk.__name__ == "cubesandbox" and _native_timeout(exc))
            ):
                return ExecuteResponse(output=f"Command timed out after {seconds}s", exit_code=124, truncated=False)
            if not self._sdk_error(exc, "CommandExitException"):
                raise
            result = exc

        output = "\n".join(part.rstrip("\n") for part in (result.stdout, result.stderr) if part)
        return ExecuteResponse(output=output, exit_code=int(result.exit_code), truncated=False)

    def stat_file(self, path: str) -> dict[str, Any] | None:
        """Probe exact byte size, directory flag, and mtime inside the sandbox."""
        try:
            target = self._map_path(path)
        except ValueError:
            return None
        return sandbox_stat_file(self, target)

    async def astat_file(self, path: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(self.stat_file, path)

    def read_bytes_range(self, path: str, *, offset: int = 0, max_bytes: int) -> bytes | None:
        """Read at most *max_bytes* bytes starting at *offset* from a sandbox file."""
        try:
            target = self._map_path(path)
        except ValueError:
            return None
        return sandbox_read_bytes_range(self, target, offset=offset, max_bytes=max_bytes)

    async def aread_bytes_range(self, path: str, *, offset: int = 0, max_bytes: int) -> bytes | None:
        return await asyncio.to_thread(lambda: self.read_bytes_range(path, offset=offset, max_bytes=max_bytes))

    def read_text_bounded(self, path: str, *, limit: int = 10_000_000) -> str | None:
        """Read up to *limit* UTF-8 characters from a sandbox file without full-file loads."""
        try:
            target = self._map_path(path)
        except ValueError:
            return None
        return sandbox_read_text_bounded(self, target, limit=limit)

    async def aread_text_bounded(self, path: str, *, limit: int = 10_000_000) -> str | None:
        return await asyncio.to_thread(lambda: self.read_text_bounded(path, limit=limit))

    def mkdir_path(self, path: str) -> None:
        """Create a directory and any missing parents inside the workspace."""
        target = self._map_path(path)
        self._run_file_command(f"mkdir -p -- {shlex.quote(target)}")

    def move_path(self, src: str, dest: str) -> None:
        """Move a file or directory inside the workspace and create missing parents."""
        source, target = self._map_path(src), self._map_path(dest)
        if self.sandbox_workspace_dir in {source, target}:
            raise ValueError("Cannot move the sandbox workspace root")
        self._run_file_command(
            f"mkdir -p -- {shlex.quote(str(PurePosixPath(target).parent))} && "
            f"mv -- {shlex.quote(source)} {shlex.quote(target)}"
        )

    def delete_path(self, path: str) -> None:
        """Remove a file or directory tree inside the workspace."""
        target = self._map_path(path)
        if target == self.sandbox_workspace_dir:
            raise ValueError("Cannot delete the sandbox workspace root")
        self._run_file_command(f"rm -rf -- {shlex.quote(target)}")

    def _run_file_command(self, command: str) -> None:
        result = self.execute(command)
        if result.exit_code != 0:
            raise OSError(result.output)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Write binary files and report each path independently."""
        fs = self._handle().files
        responses = []
        for path, content in files:
            try:
                target = PurePosixPath(self._map_path(path))
            except ValueError:
                responses.append(FileUploadResponse(path=path, error=INVALID_PATH))
                continue
            try:
                self.mkdir_path(str(target.parent))
                fs.write(str(target), content)
            except Exception as exc:
                responses.append(FileUploadResponse(path=path, error=self._file_error(target, exc)))
            else:
                responses.append(FileUploadResponse(path=path))
        return responses

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Read binary files and report each path independently."""
        fs = self._handle().files
        responses = []
        for path in paths:
            try:
                target = PurePosixPath(self._map_path(path))
            except ValueError:
                responses.append(FileDownloadResponse(path=path, content=None, error=INVALID_PATH))
                continue
            try:
                content = bytes(fs.read(str(target), format="bytes"))
            except Exception as exc:
                responses.append(FileDownloadResponse(path=path, content=None, error=self._file_error(target, exc)))
            else:
                responses.append(FileDownloadResponse(path=path, content=content))
        return responses

    def _file_error(self, path: PurePosixPath, exc: Exception) -> str:
        message = str(exc)
        lower = message.lower()
        if isinstance(exc, IsADirectoryError) or "is a directory" in lower:
            return IS_DIRECTORY
        if isinstance(exc, PermissionError) or "permission denied" in lower:
            return PERMISSION_DENIED
        if (
            isinstance(exc, FileNotFoundError)
            or self._sdk_error(exc, "FilesystemNotFoundError", "FileNotFoundException")
            or "no such file" in lower
            or "file not found" in lower
            or ("does not exist" in lower and str(path).lower() in lower)
        ):
            # Some envd versions report a directory as not found when opened as a file.
            quoted = shlex.quote(str(path))
            try:
                if self.execute(f"test -d {quoted}").exit_code == 0:
                    return IS_DIRECTORY
            except Exception:
                pass
            return FILE_NOT_FOUND
        return message or type(exc).__name__

    def _map_path(self, path: str) -> str:
        """Map an agent path onto the guest workspace directory.

        ``/inbound/a.txt`` and ``inbound/a.txt`` both become
        ``{workspace}/inbound/a.txt``. A path that is already under the workspace
        stays there. ``..``, NUL, and backslash are rejected.
        """
        root = self.sandbox_workspace_dir
        if "\x00" in path or "\\" in path:
            raise ValueError(f"Invalid sandbox path: {path!r}")
        raw = path.strip()
        if not raw or raw in {".", "./", "/"}:
            return root
        if ".." in PurePosixPath(raw).parts:
            raise ValueError(f"Invalid sandbox path: {path!r}")
        if raw == root or raw.startswith(root + "/"):
            return str(_virtual_path(raw))
        if raw.startswith("/"):
            guest = _virtual_path(raw)
            if guest == PurePosixPath("/"):
                return root
            return f"{root}{guest}"
        relative = raw
        while relative.startswith("./"):
            relative = relative.removeprefix("./")
        if not relative or relative == ".":
            return root
        return str(_virtual_path(f"{root}/{relative}"))

    def _to_virtual_path(self, container_or_any: str) -> str:
        """``{workspace}/foo`` → ``/foo`` for BackendWorkspace listings."""
        root = self.sandbox_workspace_dir
        raw = (container_or_any or "").strip().replace("\\", "/")
        if not raw or raw in {".", "./"}:
            return "/"
        if raw.startswith("/"):
            normalized = raw
        else:
            relative = raw
            while relative.startswith("./"):
                relative = relative.removeprefix("./")
            if not relative or relative == ".":
                return "/"
            normalized = f"{root}/{relative}"
        try:
            normalized = str(_virtual_path(normalized))
        except ValueError:
            return raw if raw.startswith("/") else "/"
        if normalized == root:
            return "/"
        prefix = root + "/"
        if normalized.startswith(prefix):
            return f"/{normalized[len(prefix) :]}"
        return raw if raw.startswith("/") else "/"

    def _rewrite_entry_path(self, entry: Any) -> Any:
        if isinstance(entry, dict):
            listed = entry.get("path")
            if listed is None:
                return entry
            return {**entry, "path": self._to_virtual_path(str(listed))}
        listed = getattr(entry, "path", None)
        if listed is None:
            return entry
        virtual = self._to_virtual_path(str(listed))
        if (
            dataclasses.is_dataclass(entry)
            and not isinstance(entry, type)
            and any(field.name == "path" and field.init for field in dataclasses.fields(entry))
        ):
            return dataclasses.replace(entry, path=virtual)
        replace = getattr(entry, "_replace", None)
        if isinstance(entry, tuple) and hasattr(entry, "_fields") and "path" in entry._fields and callable(replace):
            return replace(path=virtual)
        entry.path = virtual
        return entry

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> Any:
        return super().read(self._map_path(file_path), offset=offset, limit=limit)

    def write(self, file_path: str, content: str) -> Any:
        return super().write(self._map_path(file_path), content)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> Any:
        return super().edit(self._map_path(file_path), old_string, new_string, replace_all=replace_all)

    def delete(self, file_path: str) -> Any:
        return super().delete(self._map_path(file_path))

    def ls(self, path: str) -> Any:
        from deepagents.backends.protocol import LsResult

        result = super().ls(self._map_path(path))
        entries = getattr(result, "entries", None)
        rewritten = None if entries is None else [self._rewrite_entry_path(e) for e in entries]
        return LsResult(error=getattr(result, "error", None), entries=rewritten)

    def glob(self, pattern: str, path: str | None = None) -> Any:
        from deepagents.backends.protocol import GlobResult

        result = super().glob(pattern, self._map_path(path if path is not None else "/"))
        matches = getattr(result, "matches", None)
        rewritten = None if matches is None else [self._rewrite_entry_path(e) for e in matches]
        return GlobResult(
            error=getattr(result, "error", None),
            matches=rewritten,
            truncated=bool(getattr(result, "truncated", False)),
            truncation_reason=getattr(result, "truncation_reason", None),
        )

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> Any:
        from deepagents.backends.protocol import GrepResult

        mapped = self._map_path(path) if path is not None else self.sandbox_workspace_dir
        result = super().grep(pattern, path=mapped, glob=glob, max_count=max_count)
        matches = getattr(result, "matches", None)
        rewritten = None if matches is None else [self._rewrite_entry_path(e) for e in matches]
        return GrepResult(
            error=getattr(result, "error", None),
            matches=rewritten,
            truncated=bool(getattr(result, "truncated", False)),
        )

    async def als(self, path: str) -> Any:
        return await asyncio.to_thread(self.ls, path)

    async def aglob(self, pattern: str, path: str | None = None) -> Any:
        return await asyncio.to_thread(self.glob, pattern, path if path is not None else "/")

    async def agrep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> Any:
        return await asyncio.to_thread(self.grep, pattern, path, glob, max_count=max_count)

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> Any:
        return await asyncio.to_thread(self.read, file_path, offset, limit)

    async def awrite(self, file_path: str, content: str) -> Any:
        return await asyncio.to_thread(self.write, file_path, content)

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> Any:
        return await asyncio.to_thread(self.edit, file_path, old_string, new_string, replace_all)

    async def adelete(self, file_path: str) -> Any:
        return await asyncio.to_thread(self.delete, file_path)

    def close(self) -> None:
        """Release the local SDK handle and leave the remote sandbox alive."""
        sandbox, self._sandbox = self._sandbox, None
        closer = getattr(sandbox, "close", None)
        if callable(closer):
            closer()

    def destroy(self) -> None:
        """Explicitly terminate the remote sandbox."""
        try:
            self._kill()
        except Exception as exc:
            if not self._sdk_error(exc, "SandboxNotFoundError", "SandboxNotFoundException"):
                raise
        self.close()

    @property
    def archives_workspace(self) -> bool:
        """Whether a workspace mirror is configured for this sandbox."""
        return self._workspace_backup is not None

    def archive_workspace(self) -> int:
        """Copy the sandbox workspace to object storage; return the file count.

        Call this before the sandbox is destroyed, and periodically while it
        runs: the sandbox's writable layer is the only copy until it lands in
        storage.
        """
        if self._workspace_backup is None:
            raise RuntimeError("No workspace_backup configured for this CubeSandbox")
        return int(self._workspace_backup.archive(self))


_CREATION_LOCKS_GUARD = threading.Lock()
_CREATION_LOCKS: dict[tuple[tuple[str, str], ...], threading.Lock] = {}


@contextmanager
def _process_creation_lock(identity: dict[str, str]) -> Iterator[None]:
    """Serialize managed lookup and creation within this process."""
    key = tuple(sorted((str(k), str(v)) for k, v in identity.items()))
    with _CREATION_LOCKS_GUARD:
        lock = _CREATION_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _CREATION_LOCKS[key] = lock
    with lock:
        yield


@contextmanager
def _managed_lock(dsn: str | None, identity: dict[str, str]) -> Iterator[None]:
    if dsn:
        with _creation_lock(dsn, identity):
            yield
        return
    with _process_creation_lock(identity):
        yield


@contextmanager
def _creation_lock(dsn: str, identity: dict[str, str]) -> Iterator[None]:
    """Serialize discovery and creation across harness processes."""
    import psycopg

    payload = json.dumps(identity, sort_keys=True).encode()
    digest = hashlib.sha256(b"octop:cubesandbox:" + payload).digest()
    key = int.from_bytes(digest[:8], byteorder="big", signed=True)
    connect = cast(Callable[..., Any], psycopg.connect)
    with connect(dsn, connect_timeout=10) as connection:
        connection.execute("SET LOCAL lock_timeout = '60s'")
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (key,))
        yield


def _native_timeout(exc: Exception) -> bool:
    if isinstance(exc, RuntimeError):
        return str(exc).lower().startswith(("deadline_exceeded:", "command failed: http 504"))
    import httpx

    return isinstance(exc, httpx.TimeoutException)


def destroy_cube_sandbox(spec: dict[str, Any]) -> bool:
    """Reconnect to a managed CubeSandbox and destroy it.

    Returns ``True`` when an existing sandbox was found and destroyed, or
    ``False`` when no matching sandbox exists.
    """
    kwargs = {key: value for key, value in spec.items() if key != "type"}
    kwargs["reuse_only"] = True
    try:
        sandbox = CubeSandbox(**kwargs)
    except CubeSandboxMissingError:
        return False
    try:
        sandbox.destroy()
    finally:
        sandbox.close()
    return True


__all__ = ["CubeSandbox", "CubeSandboxMissingError", "destroy_cube_sandbox"]
