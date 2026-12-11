"""Floo remote sandbox backend (optional ``[floo]`` extra).

Creates a remote sandbox on construct and terminates it on :meth:`close`.
Implements the three Deep Agents ``BaseSandbox`` primitives so file tools and
``execute`` run inside a Floo sandbox: the sandbox's files live in a workspace
that needs no machine, and a micro-VM attaches only while a command runs.

Requires ``floo-sandbox``. Install with::

    pip install 'octop-harness[floo]'

Authentication is the SDK's own: set ``FLOO_API_KEY`` to a Floo API key (and
``FLOO_ORG_ID`` when a person's key must act in a specific org), or pass
``api_key`` / ``org_id`` in the backend spec. ``FLOO_KEY`` is accepted as a
fallback environment variable when ``FLOO_API_KEY`` is unset.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shlex
from collections.abc import Iterator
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
    sandbox_read_bytes_range,
    sandbox_read_text_bounded,
    sandbox_stat_file,
)

logger = logging.getLogger(__name__)

_DEFAULT_APP_NAME = "octop-harness"
_DEFAULT_TIMEOUT = 30 * 60

_MISSING = (
    "Floo backend requires the optional dependency 'floo-sandbox'. "
    "Install with: pip install 'octop-harness[floo]'."
)


def _import_floo_sandbox() -> Any:
    try:
        import floo_sandbox
    except ImportError as exc:
        raise ImportError(_MISSING) from exc
    return floo_sandbox


@contextlib.contextmanager
def _sdk_credentials(api_key: str | None, org_id: str | None) -> Iterator[None]:
    """Expose spec credentials to the SDK, which reads them from the environment.

    The SDK builds (and caches) its client from ``FLOO_API_KEY`` /
    ``FLOO_ORG_ID`` when the app is looked up, so the variables only need to
    be set for the lookup and sandbox creation; the previous values are
    restored afterwards.
    """
    overrides: dict[str, str] = {}
    if api_key:
        overrides["FLOO_API_KEY"] = api_key
    elif os.environ.get("FLOO_KEY") and not os.environ.get("FLOO_API_KEY"):
        overrides["FLOO_API_KEY"] = os.environ["FLOO_KEY"]
    if org_id:
        overrides["FLOO_ORG_ID"] = org_id
    previous = {name: os.environ.get(name) for name in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class FlooSandbox(BaseSandbox):
    """Remote Floo sandbox implementing :class:`BaseSandbox`.

    Construct via ``resolve_backend({"type": "floo", ...})``. Spec keys:
    ``app_name`` (the Floo app sandboxes are grouped under, created if
    missing), ``image`` (a registry image tag; the SDK's Debian slim image
    when omitted), ``api_key`` / ``org_id``, ``timeout`` (sandbox lifetime
    in seconds), ``command_timeout``, and ``env`` (variables every command
    runs with). :meth:`close` terminates the remote sandbox
    (agent-runtime lifecycle).
    """

    def __init__(
        self,
        *,
        app_name: str = _DEFAULT_APP_NAME,
        image: str | None = None,
        api_key: str | None = None,
        org_id: str | None = None,
        timeout: int = _DEFAULT_TIMEOUT,
        command_timeout: int | None = None,
        env: dict[str, str] | None = None,
        sandbox: Any | None = None,
        **_ignored: Any,
    ) -> None:
        self.sandbox_fs: bool = True
        self.virtual_mode: bool = True
        self._closed = False
        self._default_timeout = int(command_timeout if command_timeout is not None else timeout)
        self._sandbox: Any
        if sandbox is not None:
            self._sandbox = sandbox
            return

        floo = _import_floo_sandbox()
        create_kwargs: dict[str, Any] = {"timeout": int(timeout)}
        if image:
            create_kwargs["image"] = floo.Image.from_registry(str(image))
        if env:
            create_kwargs["env"] = dict(env)
        with _sdk_credentials(api_key, org_id):
            app = floo.App.lookup(str(app_name or _DEFAULT_APP_NAME), create_if_missing=True)
            self._sandbox = floo.Sandbox.create(app=app, **create_kwargs)
        logger.info("FlooSandbox ready id=%s app=%s image=%s", self.id, app_name, image)

    @property
    def id(self) -> str:
        sid = getattr(self._sandbox, "object_id", None) or getattr(self._sandbox, "id", None)
        return str(sid or "")

    def execute(
        self,
        command: str,
        *,
        timeout: int | None = None,
    ) -> ExecuteResponse:
        effective = timeout if timeout is not None else self._default_timeout
        process = self._sandbox.exec(
            "sh",
            "-c",
            command,
            timeout=effective if effective else None,
        )
        stdout = process.stdout.read()
        stderr = process.stderr.read()
        exit_code = process.wait()
        output = stdout if isinstance(stdout, str) else bytes(stdout).decode("utf-8", "replace")
        err_text = stderr if isinstance(stderr, str) else bytes(stderr).decode("utf-8", "replace")
        if err_text.strip():
            output = f"{output}\n{err_text}" if output else err_text
        return ExecuteResponse(
            output=output,
            exit_code=int(exit_code or 0),
            truncated=False,
        )

    def stat_file(self, path: str) -> dict[str, Any] | None:
        """Probe exact byte size, directory flag, and mtime inside the sandbox."""
        return sandbox_stat_file(self, path)

    async def astat_file(self, path: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(self.stat_file, path)

    def read_bytes_range(self, path: str, *, offset: int = 0, max_bytes: int) -> bytes | None:
        """Read at most *max_bytes* bytes starting at *offset* from a sandbox file."""
        return sandbox_read_bytes_range(self, path, offset=offset, max_bytes=max_bytes)

    async def aread_bytes_range(self, path: str, *, offset: int = 0, max_bytes: int) -> bytes | None:
        return await asyncio.to_thread(lambda: self.read_bytes_range(path, offset=offset, max_bytes=max_bytes))

    def read_text_bounded(self, path: str, *, limit: int = 10_000_000) -> str | None:
        """Read up to *limit* UTF-8 characters from a sandbox file without full-file loads."""
        return sandbox_read_text_bounded(self, path, limit=limit)

    async def aread_text_bounded(self, path: str, *, limit: int = 10_000_000) -> str | None:
        return await asyncio.to_thread(lambda: self.read_text_bounded(path, limit=limit))

    def mkdir_path(self, path: str) -> None:
        """Create a directory inside the sandbox (parents included)."""
        self._sandbox.filesystem.make_directory(path)

    def delete_path(self, path: str) -> None:
        """Delete a file or directory tree inside the sandbox."""
        self._sandbox.filesystem.remove(path, recursive=True)

    def move_path(self, src: str, dest: str) -> None:
        """Move or rename a file or directory tree inside the sandbox."""
        parent = str(PurePosixPath(dest).parent)
        result = self.execute(f"mkdir -p {shlex.quote(parent)} && mv {shlex.quote(src)} {shlex.quote(dest)}")
        if result.exit_code not in (0, None):
            raise OSError(result.output or f"move failed for {src!r} -> {dest!r}")

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        responses: list[FileUploadResponse] = []
        for path, content in files:
            if not path.startswith("/"):
                responses.append(FileUploadResponse(path=path, error=INVALID_PATH))
                continue
            try:
                # write_bytes creates the parents of the remote path.
                self._sandbox.filesystem.write_bytes(content, path)
            except Exception as exc:  # SDK error types vary; report per path
                responses.append(FileUploadResponse(path=path, error=str(exc)))
            else:
                responses.append(FileUploadResponse(path=path, error=None))
        return responses

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses: list[FileDownloadResponse] = []
        for path in paths:
            if not path.startswith("/"):
                responses.append(FileDownloadResponse(path=path, content=None, error=INVALID_PATH))
                continue
            try:
                content = self._sandbox.filesystem.read_bytes(path)
            except Exception as exc:  # SDK error types vary; report per path
                responses.append(
                    FileDownloadResponse(
                        path=path,
                        content=None,
                        error=self._classify_read_error(path, exc),
                    )
                )
            else:
                responses.append(FileDownloadResponse(path=path, content=bytes(content), error=None))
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

    def close(self) -> None:
        """Terminate the remote sandbox (idempotent)."""
        if self._closed:
            return
        self._closed = True
        terminate = getattr(self._sandbox, "terminate", None)
        if callable(terminate):
            with contextlib.suppress(Exception):
                terminate()

    def destroy(self) -> None:
        self.close()

    def __enter__(self) -> FlooSandbox:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
