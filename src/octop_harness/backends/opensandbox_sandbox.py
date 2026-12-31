"""OpenSandbox remote backend (optional ``[opensandbox]`` extra).

Default lifecycle is ephemeral: create on construct and destroy on :meth:`close`.
``persistent`` keeps the sandbox after close and reconnects by ``sandbox_id``.
Implements the three Deep Agents ``BaseSandbox`` primitives so file tools and
``execute`` run inside OpenSandbox.

Requires ``opensandbox>=0.1.16``. Install with::

    pip install 'octop-harness[opensandbox]'
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import shlex
from datetime import timedelta
from pathlib import PurePosixPath
from typing import Any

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

logger = logging.getLogger(__name__)

_DEFAULT_IMAGE = "python:3.12"
_DEFAULT_TIMEOUT = 30 * 60
_DEFAULT_FILE_MODE = 0o644
_LIFECYCLES = frozenset({"ephemeral", "persistent"})

_MISSING = (
    "OpenSandbox backend requires the optional dependency 'opensandbox'. "
    "Install with: pip install 'octop-harness[opensandbox]'."
)


def _import_opensandbox() -> Any:
    try:
        import opensandbox
    except ImportError as exc:
        raise ImportError(_MISSING) from exc
    return opensandbox


def _connection_config(
    *,
    api_key: str | None,
    domain: str | None,
    protocol: str,
    use_server_proxy: bool,
) -> Any:
    """Build a sync connection config (import path varies slightly by SDK version)."""
    kwargs: dict[str, Any] = {}
    if api_key:
        kwargs["api_key"] = api_key
    if domain:
        kwargs["domain"] = domain
    if protocol:
        kwargs["protocol"] = protocol
    if use_server_proxy:
        kwargs["use_server_proxy"] = True
    try:
        from opensandbox.config.connection_sync import ConnectionConfigSync

        return ConnectionConfigSync(**kwargs)
    except ImportError:
        pass
    try:
        from opensandbox.config import ConnectionConfigSync

        return ConnectionConfigSync(**kwargs)
    except ImportError:
        from opensandbox.config import ConnectionConfig

        return ConnectionConfig(**kwargs)


def opensandbox_spec_lifecycle(spec: dict[str, Any] | None) -> str:
    raw = str((spec or {}).get("lifecycle") or "ephemeral").strip().lower()
    return raw if raw in _LIFECYCLES else "ephemeral"


class OpenSandbox(BaseSandbox):
    """Remote OpenSandbox implementing :class:`BaseSandbox`.

    Construct via ``resolve_backend({"type": "opensandbox", ...})``.
    Ephemeral :meth:`close` destroys the remote sandbox. Persistent close
    only drops the local handle so the next start can reconnect by id.
    """

    def __init__(
        self,
        *,
        image: str = _DEFAULT_IMAGE,
        api_key: str | None = None,
        domain: str | None = None,
        protocol: str = "http",
        timeout: int = _DEFAULT_TIMEOUT,
        command_timeout: int | None = None,
        use_server_proxy: bool = False,
        lifecycle: str = "ephemeral",
        sandbox_id: str | None = None,
        reuse_only: bool = False,
        sandbox: Any | None = None,
        workspace_dir: str | None = None,
        **_ignored: Any,
    ) -> None:
        _import_opensandbox()
        from opensandbox import SandboxSync

        normalized_lifecycle = (lifecycle or "ephemeral").strip().lower()
        if normalized_lifecycle not in _LIFECYCLES:
            raise ValueError("lifecycle must be 'ephemeral' or 'persistent'")

        self.sandbox_fs: bool = True
        self.virtual_mode: bool = True
        self._closed = False
        self._lifecycle = normalized_lifecycle
        self._default_timeout = int(command_timeout if command_timeout is not None else timeout)
        mapped = bool(str(workspace_dir or "").strip())
        self._workspace_dir = guest_workspace_dir(workspace_dir=workspace_dir) if mapped else None
        self._sandbox: Any
        if sandbox is not None:
            self._sandbox = sandbox
            self._ensure_workspace_dir()
            return

        connection = _connection_config(
            api_key=api_key,
            domain=domain,
            protocol=protocol or "http",
            use_server_proxy=use_server_proxy,
        )
        bound_id = str(sandbox_id).strip() if sandbox_id else ""
        if bound_id:
            try:
                self._sandbox = SandboxSync.connect(bound_id, connection_config=connection)
                logger.info("OpenSandbox reconnected id=%s domain=%s", self.id, domain)
            except Exception:
                if reuse_only:
                    raise
                logger.info("OpenSandbox %s is gone; creating a replacement", bound_id)
            else:
                self._ensure_workspace_dir()
                return
        elif reuse_only:
            raise ValueError("reuse_only requires sandbox_id")

        create_kwargs: dict[str, Any] = {"connection_config": connection}
        idle = int(timeout)
        if idle > 0:
            create_kwargs["timeout"] = timedelta(seconds=idle)
        self._sandbox = SandboxSync.create(str(image or _DEFAULT_IMAGE), **create_kwargs)
        logger.info("OpenSandbox ready id=%s image=%s domain=%s", self.id, image, domain)
        self._ensure_workspace_dir()

    @property
    def sandbox_workspace_dir(self) -> str | None:
        """Guest workspace root when this sandbox isolates an expert directory."""
        return self._workspace_dir

    def _ensure_workspace_dir(self) -> None:
        if not self._workspace_dir:
            return
        command = f"mkdir -p -- {shlex.quote(self._workspace_dir)}"
        execution = self._sandbox.commands.run(command)
        exit_code = int(getattr(execution, "exit_code", 0) or 0)
        if exit_code not in (0,):
            stdout_parts = getattr(getattr(execution, "logs", None), "stdout", None) or []
            output = "\n".join(getattr(msg, "text", str(msg)) for msg in stdout_parts)
            raise OSError(output or f"failed to create {self._workspace_dir}")

    def _map_path(self, path: str) -> str:
        if not self._workspace_dir:
            return path
        root = self._workspace_dir
        if "\x00" in path or "\\" in path:
            raise ValueError(f"Invalid sandbox path: {path!r}")
        raw = (path or "").strip()
        if not raw or raw in {".", "./", "/"}:
            return root
        if ".." in PurePosixPath(raw).parts:
            raise ValueError(f"Invalid sandbox path: {path!r}")
        if raw == root or raw.startswith(root + "/"):
            return raw
        if raw.startswith("/"):
            return f"{root}{raw}"
        relative = raw
        while relative.startswith("./"):
            relative = relative.removeprefix("./")
        if not relative or relative == ".":
            return root
        return f"{root}/{relative}"

    def _to_virtual_path(self, container_or_any: str) -> str:
        if not self._workspace_dir:
            return container_or_any
        root = self._workspace_dir
        raw = (container_or_any or "").strip().replace("\\", "/")
        if not raw or raw in {".", "./"}:
            return "/"
        if raw == root:
            return "/"
        prefix = root + "/"
        if raw.startswith(prefix):
            return f"/{raw[len(prefix) :]}"
        return raw if raw.startswith("/") else f"/{raw}"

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

    @property
    def id(self) -> str:
        sid = getattr(self._sandbox, "id", None) or getattr(self._sandbox, "sandbox_id", None)
        return str(sid or "")

    def execute(
        self,
        command: str,
        *,
        timeout: int | None = None,
    ) -> ExecuteResponse:
        effective = timeout if timeout is not None else self._default_timeout
        if self._workspace_dir:
            command = f"cd -- {shlex.quote(self._workspace_dir)} || exit $?\n{command}"
        opts = None
        try:
            from opensandbox.models.execd import RunCommandOpts

            opts = RunCommandOpts(
                timeout=timedelta(seconds=effective) if effective else None,
            )
        except ImportError:
            opts = None
        if opts is not None:
            execution = self._sandbox.commands.run(command, opts=opts)
        else:
            execution = self._sandbox.commands.run(command)

        stdout_parts = getattr(getattr(execution, "logs", None), "stdout", None) or []
        stderr_parts = getattr(getattr(execution, "logs", None), "stderr", None) or []
        stdout = "\n".join(getattr(msg, "text", str(msg)) for msg in stdout_parts)
        stderr = "\n".join(getattr(msg, "text", str(msg)) for msg in stderr_parts)
        if not stdout and not stderr:
            stdout = str(getattr(execution, "stdout", "") or "")
            stderr = str(getattr(execution, "stderr", "") or "")
        output = stdout
        if stderr.strip():
            output = f"{output}\n{stderr}" if output else stderr
        return ExecuteResponse(
            output=output,
            exit_code=int(getattr(execution, "exit_code", 0) or 0),
            truncated=False,
        )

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
        """Create a directory inside the sandbox.

        The SDK has no directory API. ``execute`` is always available, so the
        virtual path is quoted and passed to ``mkdir -p``. When ``workspace_dir``
        is set, that path is mapped onto the expert workspace.
        """
        result = self.execute(f"mkdir -p {shlex.quote(self._map_path(path))}")
        if result.exit_code not in (0, None):
            raise OSError(result.output or f"mkdir failed for {path!r}")

    def delete_path(self, path: str) -> None:
        """Delete a file or directory tree inside the sandbox."""
        result = self.execute(f"rm -rf {shlex.quote(self._map_path(path))}")
        if result.exit_code not in (0, None):
            raise OSError(result.output or f"delete failed for {path!r}")

    def move_path(self, src: str, dest: str) -> None:
        """Move or rename a file or directory tree inside the sandbox."""
        mapped_src = self._map_path(src)
        mapped_dest = self._map_path(dest)
        parent = str(PurePosixPath(mapped_dest).parent)
        result = self.execute(
            f"mkdir -p {shlex.quote(parent)} && mv {shlex.quote(mapped_src)} {shlex.quote(mapped_dest)}"
        )
        if result.exit_code not in (0, None):
            raise OSError(result.output or f"move failed for {src!r} -> {dest!r}")

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        from opensandbox.models.filesystem import WriteEntry

        responses: list[FileUploadResponse] = [FileUploadResponse(path=path, error=None) for path, _ in files]
        entries: list[Any] = []
        valid_indices: list[int] = []
        for i, (path, content) in enumerate(files):
            if not path.startswith("/"):
                responses[i] = FileUploadResponse(path=path, error=INVALID_PATH)
                continue
            try:
                mapped = self._map_path(path)
            except ValueError:
                responses[i] = FileUploadResponse(path=path, error=INVALID_PATH)
                continue
            entries.append(WriteEntry(path=mapped, data=content, mode=_DEFAULT_FILE_MODE))
            valid_indices.append(i)
        if not entries:
            return responses
        try:
            self._sandbox.files.write_files(entries)
        except Exception as exc:  # SDK error types vary; every entry fails together; pylint: disable=broad-except
            for i in valid_indices:
                responses[i] = FileUploadResponse(path=files[i][0], error=str(exc))
        return responses

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses: list[FileDownloadResponse] = []
        reader = getattr(self._sandbox.files, "read_bytes", None)
        text_reader = getattr(self._sandbox.files, "read_file", None)
        for path in paths:
            if not path.startswith("/"):
                responses.append(FileDownloadResponse(path=path, content=None, error=INVALID_PATH))
                continue
            try:
                mapped = self._map_path(path)
            except ValueError:
                responses.append(FileDownloadResponse(path=path, content=None, error=INVALID_PATH))
                continue
            try:
                if callable(reader):
                    content = reader(mapped)
                elif callable(text_reader):
                    raw = text_reader(mapped)
                    content = raw if isinstance(raw, bytes) else str(raw).encode("utf-8")
                else:
                    raise RuntimeError("OpenSandbox SDK has no file read method")
            except Exception as exc:  # SDK error types vary; report per path; pylint: disable=broad-except
                responses.append(
                    FileDownloadResponse(
                        path=path,
                        content=None,
                        error=self._classify_read_error(mapped, exc),
                    )
                )
            else:
                responses.append(FileDownloadResponse(path=path, content=content, error=None))
        return responses

    def _classify_read_error(self, path: str, exc: Exception) -> str:
        quoted = shlex.quote(path)
        probe = self.execute(
            f"if [ -d {quoted} ]; then echo DIR; "
            f"elif [ ! -e {quoted} ]; then echo MISSING; "
            f"elif [ ! -r {quoted} ]; then echo NOREAD; "
            f"else echo OTHER; fi"
        )
        marker = (probe.output or "").strip()
        if marker == "DIR":
            return IS_DIRECTORY
        if marker == "MISSING":
            return FILE_NOT_FOUND
        if marker == "NOREAD":
            return PERMISSION_DENIED
        message = str(exc)
        if "FILE_NOT_FOUND" in message or "no such file" in message.lower():
            return FILE_NOT_FOUND
        return message

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> Any:
        if not self._workspace_dir:
            return super().read(file_path, offset=offset, limit=limit)
        return super().read(self._map_path(file_path), offset=offset, limit=limit)

    def write(self, file_path: str, content: str) -> Any:
        if not self._workspace_dir:
            return super().write(file_path, content)
        return super().write(self._map_path(file_path), content)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> Any:
        if not self._workspace_dir:
            return super().edit(file_path, old_string, new_string, replace_all=replace_all)
        return super().edit(self._map_path(file_path), old_string, new_string, replace_all=replace_all)

    def delete(self, file_path: str) -> Any:
        if not self._workspace_dir:
            return super().delete(file_path)
        return super().delete(self._map_path(file_path))

    def ls(self, path: str) -> Any:
        if not self._workspace_dir:
            return super().ls(path)
        from deepagents.backends.protocol import LsResult

        result = super().ls(self._map_path(path))
        entries = getattr(result, "entries", None)
        rewritten = None if entries is None else [self._rewrite_entry_path(e) for e in entries]
        return LsResult(error=getattr(result, "error", None), entries=rewritten)

    def glob(self, pattern: str, path: str | None = None) -> Any:
        if not self._workspace_dir:
            return super().glob(pattern, path)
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
        if not self._workspace_dir:
            return super().grep(pattern, path=path, glob=glob, max_count=max_count)
        from deepagents.backends.protocol import GrepResult

        mapped = self._map_path(path) if path is not None else self._workspace_dir
        result = super().grep(pattern, path=mapped, glob=glob, max_count=max_count)
        matches = getattr(result, "matches", None)
        rewritten = None if matches is None else [self._rewrite_entry_path(e) for e in matches]
        return GrepResult(
            error=getattr(result, "error", None),
            matches=rewritten,
            truncated=bool(getattr(result, "truncated", False)),
        )

    def close(self) -> None:
        """Drop the local handle. Ephemeral sandboxes are also destroyed."""
        if self._closed:
            return
        self._closed = True
        sandbox = self._sandbox
        if self._lifecycle == "persistent":
            closer = getattr(sandbox, "close", None)
            if callable(closer):
                with contextlib.suppress(Exception):
                    closer()
            return
        destroy = getattr(sandbox, "destroy", None)
        if callable(destroy):
            with contextlib.suppress(Exception):
                destroy()
            return
        kill = getattr(sandbox, "kill", None)
        if callable(kill):
            with contextlib.suppress(Exception):
                kill()
        closer = getattr(sandbox, "close", None)
        if callable(closer):
            with contextlib.suppress(Exception):
                closer()

    def destroy(self) -> None:
        """Stop and remove the remote sandbox, including persistent ones."""
        if self._closed and self._lifecycle != "persistent":
            return
        sandbox = self._sandbox
        self._closed = True
        destroy = getattr(sandbox, "destroy", None)
        if callable(destroy):
            with contextlib.suppress(Exception):
                destroy()
            return
        kill = getattr(sandbox, "kill", None)
        if callable(kill):
            with contextlib.suppress(Exception):
                kill()

    def __enter__(self) -> OpenSandbox:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def destroy_opensandbox_sandbox(spec: dict[str, Any]) -> bool:
    """Reconnect to a persistent OpenSandbox and destroy it."""
    sandbox_id = str(spec.get("sandbox_id") or "").strip()
    if not sandbox_id:
        return False
    sandbox = OpenSandbox(
        image=str(spec.get("image") or _DEFAULT_IMAGE),
        api_key=spec.get("api_key") if isinstance(spec.get("api_key"), str) else None,
        domain=spec.get("domain") if isinstance(spec.get("domain"), str) else None,
        protocol=str(spec.get("protocol") or "http"),
        lifecycle="persistent",
        sandbox_id=sandbox_id,
        reuse_only=True,
        use_server_proxy=bool(spec.get("use_server_proxy", False)),
    )
    try:
        sandbox.destroy()
    finally:
        sandbox.close()
    return True
