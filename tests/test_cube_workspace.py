"""Exercise the object-storage mirror of a CubeSandbox workspace."""

from __future__ import annotations

import base64
import json
import re
import shlex
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from deepagents.backends.protocol import FileDownloadResponse, FileUploadResponse, LsResult

from octop_harness.backends import CubeSandbox, MountedCompositeBackend, resolve_backend
from octop_harness.backends import cube_workspace as module
from octop_harness.backends.cube_workspace import CubeWorkspaceBackup, CubeWorkspaceError, default_workspace_prefix
from octop_harness.backends.workspace import BackendWorkspace


class FakeStorage:
    """Object storage that keeps files in a dict keyed by virtual path."""

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.files = dict(files or {})
        self.uploaded: list[tuple[str, bytes]] = []

    def glob_info(self, pattern: str, path: str = "/") -> list[dict[str, Any]]:
        del pattern
        prefix = path.rstrip("/") or "/"
        return [{"path": key, "is_dir": False} for key in sorted(self.files) if key.startswith(prefix) or prefix == "/"]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        return [
            FileDownloadResponse(
                path=path,
                content=self.files.get(path),
                error=None if path in self.files else "file_not_found",
            )
            for path in paths
        ]

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        self.uploaded.extend(files)
        self.files.update(files)
        return [FileUploadResponse(path=path) for path, _ in files]


class _SdkCommands:
    """SDK ``sandbox.commands.run`` stand-in used when a handle is attached."""

    def __init__(self) -> None:
        self.ran: list[str] = []

    def run(self, command: str, timeout: int | None = None) -> SimpleNamespace:
        del timeout
        self.ran.append(command)
        return SimpleNamespace(stdout="", stderr="", exit_code=0)


class FakeSandbox:
    """Minimal sandbox surface used by restore/archive."""

    sandbox_id = "cube-workspace-test"

    def __init__(self, files: dict[str, bytes] | None = None, find_output: str = "") -> None:
        self.files = dict(files or {})
        self.find_output = find_output
        self.written: list[tuple[str, bytes]] = []
        self.commands = _SdkCommands()

    def kill(self) -> None:
        self.files.clear()

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        self.written.extend(files)
        self.files.update(files)
        return [FileUploadResponse(path=path) for path, _ in files]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        return [
            FileDownloadResponse(
                path=path,
                content=self.files.get(path),
                error=None if path in self.files else "file_not_found",
            )
            for path in paths
        ]

    def execute(self, command: str, *, timeout: int | None = None) -> SimpleNamespace:
        del timeout
        self.commands.ran.append(command)
        return SimpleNamespace(output=self.find_output, exit_code=0)


def test_prefix_and_path_mapping() -> None:
    backup = CubeWorkspaceBackup(storage=FakeStorage(), prefix="cube-workspaces/u/a/", sandbox_dir="/workspace/")
    assert backup.prefix == "/cube-workspaces/u/a"
    assert backup.sandbox_dir == "/workspace"
    assert backup.storage_path("/notes/today.md") == "/cube-workspaces/u/a/notes/today.md"
    assert backup.sandbox_path("notes/today.md") == "/workspace/notes/today.md"
    assert default_workspace_prefix("u", "a", "agent") == "/cube-workspaces/u/a"
    assert default_workspace_prefix("u", "a", "user") == "/cube-workspaces/u/a"


def test_restore_only_takes_its_own_prefix() -> None:
    storage = FakeStorage(
        {
            "/cube-workspaces/u/a/notes/today.md": b"hello",
            "/cube-workspaces/u/a/src/main.py": b"print(1)",
            "/cube-workspaces/u/b/notes/today.md": b"other agent",
        }
    )
    sandbox = FakeSandbox()
    backup = CubeWorkspaceBackup(storage=storage, prefix="/cube-workspaces/u/a")

    assert backup.restore(sandbox) == 2
    assert sorted(sandbox.written) == [
        ("/workspace/notes/today.md", b"hello"),
        ("/workspace/src/main.py", b"print(1)"),
    ]


def test_restore_fails_loudly_when_storage_cannot_be_read() -> None:
    storage = FakeStorage({"/cube-workspaces/u/a/ghost.md": b""})
    storage.download_files = lambda paths: [  # type: ignore[method-assign]
        FileDownloadResponse(path=paths[0], content=None, error="access_denied")
    ]
    backup = CubeWorkspaceBackup(storage=storage, prefix="/cube-workspaces/u/a")
    with pytest.raises(CubeWorkspaceError, match="cannot read"):
        backup.restore(FakeSandbox())


def test_archive_maps_sandbox_paths_back_to_storage() -> None:
    sandbox = FakeSandbox(
        files={"/workspace/notes/today.md": b"hello", "/workspace/src/main.py": b"print(1)"},
        find_output="/workspace/notes/today.md\n/workspace/src/main.py\n",
    )
    storage = FakeStorage()
    backup = CubeWorkspaceBackup(storage=storage, prefix="/cube-workspaces/u/a")

    assert backup.archive(sandbox) == 2
    assert sorted(storage.uploaded) == [
        ("/cube-workspaces/u/a/notes/today.md", b"hello"),
        ("/cube-workspaces/u/a/src/main.py", b"print(1)"),
    ]


def test_archive_refuses_a_runaway_workspace() -> None:
    sandbox = FakeSandbox(find_output="/workspace/a\n/workspace/b\n/workspace/c\n")
    backup = CubeWorkspaceBackup(storage=FakeStorage(), prefix="/cube-workspaces/u/a", max_files=2)
    with pytest.raises(CubeWorkspaceError, match="more than 2 files"):
        backup.archive(sandbox)


def test_backup_is_wired_into_a_managed_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_from_spec(spec: dict[str, Any], **kwargs: Any) -> CubeWorkspaceBackup:
        captured.update(spec=spec, **kwargs)
        return CubeWorkspaceBackup(storage=FakeStorage(), prefix=kwargs["prefix"])

    monkeypatch.setattr(module, "workspace_backup_from_spec", fake_from_spec)
    remote = resolve_backend(
        {
            "type": "cubesandbox",
            "sandbox": FakeSandbox(),
            "octop_user": "alice",
            "octop_agent": "bot-1",
            "workspace_backup": {"type": "cos", "bucket": "artifacts"},
        }
    )

    assert isinstance(remote, CubeSandbox)
    assert captured["spec"] == {"type": "cos", "bucket": "artifacts"}
    assert captured["prefix"] == "/cube-workspaces/alice/bot-1"
    assert captured["sandbox_dir"] == "/workspace"
    assert remote._workspace_backup.prefix == "/cube-workspaces/alice/bot-1"


def test_user_scope_backup_uses_per_expert_guest_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_from_spec(spec: dict[str, Any], **kwargs: Any) -> CubeWorkspaceBackup:
        captured.update(spec=spec, **kwargs)
        return CubeWorkspaceBackup(
            storage=FakeStorage(),
            prefix=kwargs["prefix"],
            sandbox_dir=kwargs["sandbox_dir"],
        )

    monkeypatch.setattr(module, "workspace_backup_from_spec", fake_from_spec)
    remote = resolve_backend(
        {
            "type": "cubesandbox",
            "sandbox": FakeSandbox(),
            "octop_user": "alice",
            "octop_agent": "bot-1",
            "octop_scope": "user",
            "workspace_backup": {"type": "cos", "bucket": "artifacts"},
        },
        workspace_dir="/home/octop/agents/bot-1",
    )

    assert isinstance(remote, CubeSandbox)
    assert remote.sandbox_workspace_dir == "/home/octop/agents/bot-1"
    assert captured["prefix"] == "/cube-workspaces/alice/bot-1"
    assert captured["sandbox_dir"] == "/home/octop/agents/bot-1"


def test_backup_options_reject_incomplete_specs() -> None:
    with pytest.raises(ValueError, match="require a workspace_backup spec"):
        resolve_backend({"type": "cubesandbox", "sandbox": FakeSandbox(), "workspace_backup_prefix": "/x"})
    with pytest.raises(ValueError, match="requires octop_user and octop_agent"):
        resolve_backend({"type": "cubesandbox", "sandbox": FakeSandbox(), "workspace_backup": {"type": "cos"}})
    with pytest.raises(ValueError, match="not both"):
        CubeSandbox(
            sandbox=FakeSandbox(),
            octop_user="alice",
            octop_agent="bot-1",
            restore_workspace=lambda _: None,
            workspace_backup=CubeWorkspaceBackup(storage=FakeStorage(), prefix="/p"),
        )


def test_archive_requires_a_configured_backup() -> None:
    remote = CubeSandbox(sandbox=FakeSandbox())
    assert remote.archives_workspace is False
    with pytest.raises(RuntimeError, match="No workspace_backup"):
        remote.archive_workspace()
    backed = CubeSandbox(
        sandbox=FakeSandbox(),
        octop_user="alice",
        octop_agent="bot-1",
        workspace_backup=CubeWorkspaceBackup(storage=FakeStorage(), prefix="/p"),
    )
    assert backed.archives_workspace is True


class _InMemorySdkFiles:
    def __init__(self, store: dict[str, bytes]) -> None:
        self._store = store

    def write(self, path: str, content: bytes) -> None:
        self._store[path] = bytes(content)

    def read(self, path: str, *, format: str = "bytes") -> bytes:
        del format
        if path not in self._store:
            raise FileNotFoundError(path)
        return self._store[path]


class _InMemorySdkCommands:
    def __init__(self, store: dict[str, bytes]) -> None:
        self._store = store

    def run(self, command: str, *, timeout: int = 120) -> SimpleNamespace:
        del timeout
        tokens = shlex.split(command)
        if "find" in tokens:
            idx = tokens.index("find")
            root = tokens[idx + 1].rstrip("/")
            prefix = f"{root}/"
            matches = sorted(k for k in self._store if k.startswith(prefix))
            return SimpleNamespace(stdout="\n".join(matches), stderr="", exit_code=0)
        mv_match = re.search(r"mv -- (.+?) (.+)$", command)
        if mv_match:
            src = shlex.split(mv_match.group(1))[0]
            dest = shlex.split(mv_match.group(2))[0]
            if src in self._store:
                self._store[dest] = self._store.pop(src)
            return SimpleNamespace(stdout="", stderr="", exit_code=0)
        rm_match = re.search(r"rm -rf -- (.+)$", command)
        if rm_match:
            target = shlex.split(rm_match.group(1))[0].rstrip("/")
            for key in [k for k in self._store if k == target or k.startswith(f"{target}/")]:
                del self._store[key]
            return SimpleNamespace(stdout="", stderr="", exit_code=0)
        b64_match = re.search(r"base64\.b64decode\('([^']+)'\)", command)
        if b64_match and "max_bytes =" in command:
            path = base64.b64decode(b64_match.group(1)).decode("utf-8")
            offset_m = re.search(r"offset = (\d+)", command)
            max_m = re.search(r"max_bytes = (\d+)", command)
            offset = int(offset_m.group(1)) if offset_m else 0
            max_bytes = int(max_m.group(1)) if max_m else 0
            if path not in self._store:
                payload: dict[str, Any] = {"error": "file_not_found"}
            else:
                data = self._store[path]
                chunk = data[offset : offset + max_bytes] if max_bytes > 0 else b""
                payload = {
                    "b64": base64.b64encode(chunk).decode("ascii"),
                    "eof": offset + len(chunk) >= len(data),
                    "size": len(data),
                }
            return SimpleNamespace(stdout=json.dumps(payload), stderr="", exit_code=0)
        return SimpleNamespace(stdout="", stderr="", exit_code=0)


class _InMemorySdkSandbox:
    sandbox_id = "cube-in-memory"

    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}
        self.files = _InMemorySdkFiles(self.store)
        self.commands = _InMemorySdkCommands(self.store)

    def kill(self) -> None:
        self.store.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("sandbox_dir", ["/workspace", "/data/ws"])
async def test_backend_workspace_writes_inbound_under_sandbox_dir_and_archives(
    tmp_path: Path, sandbox_dir: str
) -> None:
    sdk_sandbox = _InMemorySdkSandbox()
    storage = FakeStorage()
    backup = CubeWorkspaceBackup(
        storage=storage,
        prefix="/cube-workspaces/alice/bot-1",
        sandbox_dir=sandbox_dir,
    )
    remote = CubeSandbox(
        sandbox=sdk_sandbox,
        octop_user="alice",
        octop_agent="bot-1",
        workspace_backup=backup,
    )
    ws = BackendWorkspace(remote, tmp_path / "host-ws")

    await ws.aupload_bytes("inbound/1783510288_report.pdf", b"%PDF-1.4")
    ws.write_text("SOUL.md", "hello", force=True)
    ws.mkdir("drafts")
    await ws.aupload_bytes("drafts/a.txt", b"draft")
    ws.move("drafts/a.txt", "drafts/b.txt")

    assert sdk_sandbox.store == {
        f"{sandbox_dir}/inbound/1783510288_report.pdf": b"%PDF-1.4",
        f"{sandbox_dir}/SOUL.md": b"hello",
        f"{sandbox_dir}/drafts/b.txt": b"draft",
    }
    assert await ws.adownload_bytes("inbound/1783510288_report.pdf") == b"%PDF-1.4"
    assert ws.read_text("SOUL.md") == "hello"

    async def fake_als(_p: str) -> LsResult:
        return LsResult(entries=[{"path": f"{sandbox_dir}/inbound/1783510288_report.pdf", "is_dir": False}])

    remote.als = fake_als  # type: ignore[method-assign]
    remote.ls = lambda _p: LsResult(  # type: ignore[method-assign]
        entries=[{"path": f"{sandbox_dir}/inbound/1783510288_report.pdf", "is_dir": False}]
    )
    listed = await ws.als("inbound")
    assert listed is not None and listed.entries is not None
    assert [entry["path"] for entry in listed.entries] == ["inbound/1783510288_report.pdf"]
    assert ws.list_dir("inbound") == [{"path": "inbound/1783510288_report.pdf", "is_dir": False}]

    assert remote.archive_workspace() == 3
    assert storage.files == {
        "/cube-workspaces/alice/bot-1/inbound/1783510288_report.pdf": b"%PDF-1.4",
        "/cube-workspaces/alice/bot-1/SOUL.md": b"hello",
        "/cube-workspaces/alice/bot-1/drafts/b.txt": b"draft",
    }

    ws.delete("drafts/b.txt")
    assert f"{sandbox_dir}/drafts/b.txt" not in sdk_sandbox.store


def test_composite_cubesandbox_preserves_sandbox_workspace_dir_and_archive(tmp_path: Path) -> None:
    sdk_sandbox = _InMemorySdkSandbox()
    storage = FakeStorage()
    backup = CubeWorkspaceBackup(storage=storage, prefix="/cube-workspaces/alice/bot-1")
    remote = CubeSandbox(
        sandbox=sdk_sandbox,
        octop_user="alice",
        octop_agent="bot-1",
        workspace_backup=backup,
    )
    composite = MountedCompositeBackend(default=remote, routes={})
    assert composite.sandbox_fs is True
    assert composite.sandbox_workspace_dir == "/workspace"
    assert composite.archives_workspace is True

    ws = BackendWorkspace(composite, tmp_path / "host-ws")
    ws.upload_bytes("inbound/photo.png", b"png")
    assert sdk_sandbox.store == {"/workspace/inbound/photo.png": b"png"}
    assert composite.archive_workspace() == 1
    assert storage.files == {"/cube-workspaces/alice/bot-1/inbound/photo.png": b"png"}


def test_host_workspace_prefix_remaps_to_sandbox_dir_but_external_abs_paths_stay_unchanged(
    tmp_path: Path,
) -> None:
    host_ws = (tmp_path / "host-ws").resolve()
    host_ws.mkdir()
    sdk_sandbox = _InMemorySdkSandbox()
    remote = CubeSandbox(
        sandbox=sdk_sandbox,
        octop_user="alice",
        octop_agent="bot-1",
        workspace_backup=CubeWorkspaceBackup(storage=FakeStorage(), prefix="/cube-workspaces/alice/bot-1"),
    )
    ws = BackendWorkspace(remote, host_ws)

    assert ws.resolve_path(str(host_ws / "inbound" / "doc.pdf")) == "/workspace/inbound/doc.pdf"
    assert ws.resolve_path("/workspace/inbound/doc.pdf") == "/workspace/inbound/doc.pdf"
    assert ws.resolve_path("/tmp/outside.txt") == "/tmp/outside.txt"
    ws.upload_bytes(str(host_ws / "inbound" / "doc.pdf"), b"pdf")
    assert sdk_sandbox.store == {"/workspace/inbound/doc.pdf": b"pdf"}
