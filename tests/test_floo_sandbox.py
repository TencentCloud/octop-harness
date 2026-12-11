"""Tests for the Floo sandbox backend (mocked SDK — no live server)."""

from __future__ import annotations

import os
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from deepagents.backends.protocol import FILE_NOT_FOUND

from octop_harness.backends import resolve_backend, spec_supports_execution


def _process(*, stdout: str = "ok", stderr: str = "", exit_code: int = 0) -> MagicMock:
    process = MagicMock()
    process.stdout.read.return_value = stdout
    process.stderr.read.return_value = stderr
    process.wait.return_value = exit_code
    return process


@pytest.fixture
def mock_floo() -> Any:
    sandbox = MagicMock()
    sandbox.object_id = "floo-test-id"
    sandbox.exec.return_value = _process()
    sandbox.filesystem.read_bytes.return_value = b"hello"
    sandbox.terminate.return_value = None

    app_cls = MagicMock()
    app_cls.lookup.return_value = MagicMock(name="app")
    sandbox_cls = MagicMock()
    sandbox_cls.create.return_value = sandbox
    image_cls = MagicMock()

    module = MagicMock(App=app_cls, Sandbox=sandbox_cls, Image=image_cls)
    with patch.dict("sys.modules", {"floo_sandbox": module}):
        yield app_cls, sandbox_cls, sandbox, image_cls


class TestSpecSupportsExecution:
    def test_floo_string(self) -> None:
        assert spec_supports_execution("floo") is True

    def test_floo_dict(self) -> None:
        assert spec_supports_execution({"type": "floo", "app_name": "demo"}) is True


class TestMissingDependency:
    def test_import_error_mentions_extra(self) -> None:
        import builtins

        real_import = builtins.__import__

        def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "floo_sandbox" or name.startswith("floo_sandbox."):
                raise ImportError("No module named floo_sandbox")
            return real_import(name, *args, **kwargs)

        with (
            patch("builtins.__import__", side_effect=_fake_import),
            pytest.raises(ImportError, match=r"octop-harness\[floo\]"),
        ):
            resolve_backend({"type": "floo"})


class TestLifecycle:
    def test_resolve_creates_and_close_terminates(self, mock_floo: Any) -> None:
        app_cls, sandbox_cls, sandbox, _image = mock_floo
        backend = resolve_backend({"type": "floo", "app_name": "demo", "api_key": "k"})
        app_cls.lookup.assert_called_once_with("demo", create_if_missing=True)
        sandbox_cls.create.assert_called_once()
        assert backend.id == "floo-test-id"
        result = backend.execute("echo hi")
        sandbox.exec.assert_called_once_with("sh", "-c", "echo hi", timeout=1800)
        assert result.exit_code == 0
        assert "ok" in result.output
        backend.close()
        sandbox.terminate.assert_called_once()
        backend.close()
        assert sandbox.terminate.call_count == 1

    def test_api_key_is_scoped_to_creation(self, mock_floo: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("FLOO_API_KEY", raising=False)
        monkeypatch.delenv("FLOO_KEY", raising=False)
        app_cls, _sandbox_cls, _sandbox, _image = mock_floo
        seen: dict[str, str | None] = {}

        def _lookup(*_args: Any, **_kwargs: Any) -> Any:
            seen["key"] = os.environ.get("FLOO_API_KEY")
            return MagicMock(name="app")

        app_cls.lookup.side_effect = _lookup
        resolve_backend({"type": "floo", "api_key": "spec-key"})
        assert seen["key"] == "spec-key"
        assert "FLOO_API_KEY" not in os.environ

    def test_image_tag_uses_registry_image(self, mock_floo: Any) -> None:
        _app, sandbox_cls, _sandbox, image_cls = mock_floo
        resolve_backend({"type": "floo", "image": "python:3.12"})
        image_cls.from_registry.assert_called_once_with("python:3.12")
        assert sandbox_cls.create.call_args.kwargs["image"] is image_cls.from_registry.return_value

    def test_upload_and_download(self, mock_floo: Any) -> None:
        _app, _sandbox_cls, sandbox, _image = mock_floo
        backend = resolve_backend({"type": "floo"})
        uploaded = backend.upload_files([("/tmp/a.txt", b"abc")])
        assert uploaded[0].error is None
        sandbox.filesystem.write_bytes.assert_called_once_with(b"abc", "/tmp/a.txt")
        downloaded = backend.download_files(["/tmp/a.txt"])
        assert downloaded[0].content == b"hello"
        rejected = backend.upload_files([("relative.txt", b"x")])
        assert rejected[0].error is not None
        rejected_download = backend.download_files(["relative.txt"])
        assert rejected_download[0].error is not None

    def test_mkdir_and_delete_use_filesystem_api(self, mock_floo: Any) -> None:
        _app, _sandbox_cls, sandbox, _image = mock_floo
        backend = resolve_backend({"type": "floo"})
        backend.mkdir_path("/workspace/skills")
        sandbox.filesystem.make_directory.assert_called_once_with("/workspace/skills")
        backend.delete_path("/skills/demo")
        sandbox.filesystem.remove.assert_called_once_with("/skills/demo", recursive=True)

    def test_move_path_creates_parent_and_quotes(self, mock_floo: Any) -> None:
        _app, _sandbox_cls, sandbox, _image = mock_floo
        backend = resolve_backend({"type": "floo"})
        backend.move_path("/old;rm", "/new name/file;x")
        command = sandbox.exec.call_args.args[2]
        assert command == "mkdir -p '/new name' && mv '/old;rm' '/new name/file;x'"

    def test_move_path_nonzero_exit_raises(self, mock_floo: Any) -> None:
        _app, _sandbox_cls, sandbox, _image = mock_floo
        sandbox.exec.return_value = _process(stdout="missing", exit_code=1)
        backend = resolve_backend({"type": "floo"})
        with pytest.raises(OSError, match="missing"):
            backend.move_path("/skills/old", "/skills/new")

    def test_download_missing_file_classifies_error(self, mock_floo: Any) -> None:
        _app, _sandbox_cls, sandbox, _image = mock_floo
        sandbox.filesystem.read_bytes.side_effect = RuntimeError("boom")
        sandbox.exec.return_value = _process(stdout="MISSING\n")
        backend = resolve_backend({"type": "floo"})
        downloaded = backend.download_files(["/tmp/nope.txt"])
        assert downloaded[0].content is None
        assert downloaded[0].error == FILE_NOT_FOUND
