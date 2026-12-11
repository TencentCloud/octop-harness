"""Regression coverage for root-mounted virtual workspace keys."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from deepagents.backends import FilesystemBackend

from octop_harness.backends.composite import MountedCompositeBackend
from octop_harness.backends.workspace import BackendWorkspace, _is_fs_root, _virtual_key_under_mount


@dataclass(eq=False)
class _RelayBackend:
    aupload_files: AsyncMock
    virtual_mode: bool = True
    root_dir: str = "/"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (PureWindowsPath("C:/"), True),
        (PureWindowsPath("D:/"), True),
        (PureWindowsPath("//server/share/"), True),
        (PureWindowsPath("C:/Users"), False),
        (PurePosixPath("/"), True),
    ],
)
def test_filesystem_roots(path, expected) -> None:
    assert _is_fs_root(path) is expected


@pytest.mark.parametrize(
    ("root", "local", "expected"),
    [
        (PureWindowsPath("C:/"), PureWindowsPath("C:/users/agent/inbound/a.png"), "/C:/users/agent/inbound/a.png"),
        (PureWindowsPath("D:/"), PureWindowsPath("C:/users/agent/inbound/a.png"), "/C:/users/agent/inbound/a.png"),
        (
            PureWindowsPath("//server/share/"),
            PureWindowsPath("//server/share/agent/a.png"),
            "/server/share/agent/a.png",
        ),
        (PurePosixPath("/"), PurePosixPath("/data/agent/a.png"), "/data/agent/a.png"),
        (PureWindowsPath("C:/data"), PureWindowsPath("C:/data/agent/a.png"), "/agent/a.png"),
        (PureWindowsPath("D:/data"), PureWindowsPath("C:/data/agent/a.png"), None),
        (PurePosixPath("/data"), PurePosixPath("/data/agent/a.png"), "/agent/a.png"),
        (PurePosixPath("/data"), PurePosixPath("/other/a.png"), None),
    ],
)
def test_virtual_keys_preserve_root_anchors(root, local, expected) -> None:
    backend = SimpleNamespace(virtual_mode=True)
    with patch("octop_harness.backends.workspace._backend_cwd", return_value=root):
        assert _virtual_key_under_mount(local, backend) == expected


@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.parametrize(
    ("root", "local", "expected"),
    [
        (PureWindowsPath("C:/"), PureWindowsPath("C:/users/agent/a.png"), "/users/agent/a.png"),
        (PureWindowsPath("D:/"), PureWindowsPath("C:/users/agent/a.png"), None),
        (PureWindowsPath("//server/share/"), PureWindowsPath("//server/share/agent/a.png"), "/agent/a.png"),
        (PurePosixPath("/"), PurePosixPath("/data/agent/a.png"), "/data/agent/a.png"),
    ],
)
def test_local_filesystem_root_keeps_mount_relative_keys(tmp_path: Path, composite, root, local, expected) -> None:
    backend = FilesystemBackend(root_dir=str(tmp_path), virtual_mode=True)
    if composite:
        backend = MountedCompositeBackend(default=backend, routes={})
    with patch("octop_harness.backends.workspace._backend_cwd", return_value=root):
        assert _virtual_key_under_mount(local, backend) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("composite", [False, True])
async def test_root_mounted_upload_reaches_backend(tmp_path: Path, composite: bool) -> None:
    upload = AsyncMock(return_value=[SimpleNamespace(error=None)])
    backend = _RelayBackend(upload)
    if composite:
        backend = MountedCompositeBackend(default=backend, routes={})
    workspace = BackendWorkspace(backend, tmp_path)

    await workspace.aupload_bytes("inbound/a.png", b"image")

    expected = "/" + (tmp_path.resolve() / "inbound/a.png").as_posix().lstrip("/")
    upload.assert_awaited_once_with([(expected, b"image")])
    assert not (tmp_path / "inbound/a.png").exists()
