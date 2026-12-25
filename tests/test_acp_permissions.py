"""ACPPermissionAdapter: which requests are denied without asking."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from octop_harness.acp.permissions import ACPPermissionAdapter

posix_only = pytest.mark.skipif(os.name != "posix", reason="shell commands with POSIX paths")


def _adapter(tmp_path: Path) -> tuple[ACPPermissionAdapter, Path]:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    return ACPPermissionAdapter(cwd=str(workspace)), workspace


def _command(command: Any, **raw: Any) -> dict[str, Any]:
    return {"title": "Run", "kind": "execute", "rawInput": {"command": command, **raw}}


def test_paths_are_compared_by_component(tmp_path: Path) -> None:
    adapter, workspace = _adapter(tmp_path)
    sibling = tmp_path / "ws-secrets" / "id_rsa"
    assert adapter.is_hard_blocked({"locations": [{"path": str(sibling)}]}) is True
    assert adapter.is_hard_blocked({"locations": [{"path": str(workspace / "src" / "a.py")}]}) is False
    assert adapter.is_hard_blocked({"locations": [{"path": "src/a.py"}]}) is False
    assert adapter.is_hard_blocked({"locations": [{"path": "../outside.txt"}]}) is True


def test_every_path_is_checked_but_only_five_are_shown(tmp_path: Path) -> None:
    adapter, workspace = _adapter(tmp_path)
    inside = [{"path": str(workspace / f"f{index}.txt")} for index in range(5)]
    outside = {"path": str(tmp_path / "elsewhere.txt")}
    assert adapter.is_hard_blocked({"locations": inside}) is False
    assert adapter.is_hard_blocked({"locations": [*inside, outside]}) is True
    suspended = adapter.build_suspended_permission(
        runner="fake",
        tool_call={"toolCallId": "c1", "locations": [*inside, outside]},
        options=[],
    )
    assert len(suspended.paths) == 5
    assert suspended.tool_call_id == "c1"


@pytest.mark.parametrize("key", ["path", "file_path", "filePath", "target", "destination"])
def test_path_like_raw_input_keys_are_checked(tmp_path: Path, key: str) -> None:
    adapter, workspace = _adapter(tmp_path)
    assert adapter.is_hard_blocked({"rawInput": {key: str(tmp_path / "elsewhere.txt")}}) is True
    assert adapter.is_hard_blocked({"rawInput": {key: str(workspace / "note.txt")}}) is False


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf /",
        "rm  -rf   /",
        "rm -fr /",
        "rm -r -f /",
        "rm -f -R /*",
        "rm --recursive --force ~",
        "rm -rf $HOME",
        "sudo rm -rf build",
        "sudo -u root rm -fr build",
        "cd build && rm -rf /",
        "bash -lc 'rm -rf /'",
        "echo `rm -rf /`",
        "mkfs.ext4 /dev/sda1",
        "dd  if=/dev/zero of=/dev/sda",
        ["bash", "-lc", "rm -rf /"],
        ["rm", "-rf", "/"],
    ],
)
def test_destructive_commands_are_blocked_however_they_are_written(tmp_path: Path, command: Any) -> None:
    adapter, _workspace = _adapter(tmp_path)
    assert adapter.is_hard_blocked(_command(command)) is True


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf build",
        "rm -rf ./build/*",
        "rm -rf *",
        "rm notes.txt",
        "echo add if=1",
        "git commit -m 'rm -rf / is dangerous'",
        "ls -la",
        ["npm", "run", "build"],
    ],
)
def test_ordinary_commands_are_not_blocked(tmp_path: Path, command: Any) -> None:
    adapter, _workspace = _adapter(tmp_path)
    assert adapter.is_hard_blocked(_command(command)) is False


def test_command_and_separate_args_are_read_together(tmp_path: Path) -> None:
    adapter, _workspace = _adapter(tmp_path)
    assert adapter.is_hard_blocked(_command("rm", args=["-rf", "/"])) is True
    assert adapter.is_hard_blocked(_command("rm", args=["-rf", "build"])) is False


@posix_only
def test_recursive_delete_follows_the_workspace_boundary(tmp_path: Path) -> None:
    adapter, workspace = _adapter(tmp_path)
    assert adapter.is_hard_blocked(_command(f"rm -rf {workspace / 'build'}")) is False
    assert adapter.is_hard_blocked(_command(f"rm -rf {tmp_path / 'ws-secrets'}")) is True
    assert adapter.is_hard_blocked(_command("rm -rf ../ws-secrets")) is True


def test_list_command_is_shown_as_one_command_line(tmp_path: Path) -> None:
    adapter, _workspace = _adapter(tmp_path)
    suspended = adapter.build_suspended_permission(
        runner="fake",
        tool_call=_command(["bash", "-lc", "npm test"]),
        options=[],
    )
    assert suspended.command == "bash -lc 'npm test'"
