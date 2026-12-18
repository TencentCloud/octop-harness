"""Tests for octop_harness.backends.probe."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from octop_harness.backends.probe import probe_backend


def test_probe_filesystem_roundtrip(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    result = probe_backend(
        {"type": "filesystem", "root_dir": str(root), "virtual_mode": True},
    )
    assert result["ok"] is True
    assert result.get("message_key") == "probe_roundtrip_ok"


def test_probe_incomplete_cos() -> None:
    result = probe_backend({"type": "cos", "bucket": "only-bucket"})
    assert result["ok"] is False


def test_probe_postgres_missing_host() -> None:
    result = probe_backend({"type": "postgres"})
    assert result["ok"] is False


def test_probe_e2b_compat_disposable_roundtrip_and_destroys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from octop_harness.backends import e2b_compat_sandbox

    sandbox = MagicMock()
    sandbox.sandbox_workspace_dir = "/workspace"
    sandbox.upload_files.return_value = [MagicMock(error=None)]
    sandbox.download_files.return_value = [MagicMock(error=None, content=b"")]
    sandbox.execute.return_value.exit_code = 0

    def upload(files: list[tuple[str, bytes]]) -> list[Any]:
        sandbox.download_files.return_value[0].content = files[0][1]
        return [MagicMock(error=None)]

    sandbox.upload_files.side_effect = upload
    create = MagicMock(return_value=sandbox)
    monkeypatch.setattr(e2b_compat_sandbox, "E2BCompatSandbox", create)

    result = probe_backend(
        {
            "type": "e2b_compat",
            "template": "tpl-custom",
            "lifecycle": "persistent",
            "octop_user": "u1",
            "octop_agent": "a1",
        }
    )
    assert result == {"ok": True, "message_key": "probe_roundtrip_ok"}
    create.assert_called_once_with(
        template="tpl-custom",
        workspace_dir="/workspace",
        lifecycle="ephemeral",
        timeout=120,
        command_timeout=15,
    )
    probe_path = sandbox.upload_files.call_args.args[0][0][0]
    assert probe_path.startswith("/workspace/.harness-probe-")
    assert sandbox.download_files.call_args.args[0] == [probe_path]
    assert probe_path in sandbox.execute.call_args.args[0]
    sandbox.execute.assert_called_once()
    sandbox.destroy.assert_called_once()
    sandbox.close.assert_called_once()


def test_probe_e2b_compat_missing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    from octop_harness.backends import e2b_compat_sandbox

    monkeypatch.setattr(e2b_compat_sandbox, "e2b", types.SimpleNamespace())
    monkeypatch.delenv("E2B_API_URL", raising=False)
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    monkeypatch.delenv("E2B_DOMAIN", raising=False)
    result = probe_backend({"type": "e2b_compat"})
    assert result["ok"] is False
    assert "e2b_api_url" in result["message"].lower()


@pytest.mark.parametrize("failure_mode", ["upload", "execute", "read_mismatch"])
def test_probe_e2b_compat_failure_still_destroys(
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    from octop_harness.backends import e2b_compat_sandbox

    sandbox = MagicMock()
    sandbox.sandbox_workspace_dir = "/workspace"
    if failure_mode == "upload":
        sandbox.upload_files.return_value = [MagicMock(error="disk full")]
    else:
        sandbox.upload_files.return_value = [MagicMock(error=None)]
    if failure_mode == "execute":
        sandbox.execute.return_value.exit_code = 1
    else:
        sandbox.execute.return_value.exit_code = 0
    if failure_mode == "read_mismatch":
        sandbox.download_files.return_value = [MagicMock(error=None, content=b"wrong")]
    else:
        sandbox.download_files.return_value = [MagicMock(error=None, content=b"")]

    monkeypatch.setattr(e2b_compat_sandbox, "E2BCompatSandbox", MagicMock(return_value=sandbox))

    result = probe_backend({"type": "e2b_compat", "template": "tpl-custom"})
    assert result["ok"] is False
    sandbox.destroy.assert_called_once()
    sandbox.close.assert_called_once()


def test_probe_cubesandbox_roundtrip_and_missing_template(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = probe_backend({"type": "cubesandbox"})
    assert missing["ok"] is False
    assert missing.get("message_key") == "probe_config_incomplete"

    from octop_harness.backends import cube_sandbox

    sandbox = MagicMock()
    sandbox.upload_files.return_value = [MagicMock(error=None)]
    sandbox.download_files.return_value = [MagicMock(error=None, content=b"")]
    sandbox.execute.return_value.exit_code = 0

    def upload(files: list[tuple[str, bytes]]) -> list[Any]:
        sandbox.download_files.return_value[0].content = files[0][1]
        return [MagicMock(error=None)]

    sandbox.upload_files.side_effect = upload
    create = MagicMock(return_value=sandbox)
    monkeypatch.setattr(cube_sandbox, "CubeSandbox", create)

    result = probe_backend({"type": "cubesandbox", "template": "tpl-cube"})
    assert result == {"ok": True, "message_key": "probe_roundtrip_ok"}
    create.assert_called_once_with(template="tpl-cube", timeout=120, command_timeout=15)
    sandbox.destroy.assert_called_once()
    sandbox.close.assert_called_once()
