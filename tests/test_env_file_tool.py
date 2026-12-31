"""Security validation tests for read_env_file and write_env_file."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from deepagents.backends import FilesystemBackend

from octop_harness.backends.workspace import BackendWorkspace
from octop_harness.builtin.tools.env_file import build_env_file_tools


def _env_tools(tmp_path: Path):
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=False)
    workspace = BackendWorkspace(backend, tmp_path)
    tools = {tool.name: tool for tool in build_env_file_tools(workspace)}
    return tools["read_env_file"], tools["write_env_file"]


@pytest.mark.asyncio
@pytest.mark.parametrize("target", [".env", ".env.local", "sub/.env"])
async def test_write_and_read_env_file_allow_dotenv_paths(tmp_path: Path, target: str) -> None:
    read_tool, write_tool = _env_tools(tmp_path)

    written = json.loads(await write_tool.ainvoke({"file": target, "updates": {"APP_KEY": "ok"}}))
    assert "error" not in written
    assert written["keys"] == ["APP_KEY"]

    read = json.loads(await read_tool.ainvoke({"file": target}))
    assert "error" not in read
    assert read["values"] == {"APP_KEY": "ok"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target",
    [
        "notes.txt",
        "sitecustomize.py",
        "../.env",
        "/tmp/.env",
        "~/.env",
        "C:\\temp\\.env",
        "sub/../../.env",
    ],
)
async def test_env_tools_reject_non_dotenv_and_unsafe_paths(tmp_path: Path, target: str) -> None:
    read_tool, write_tool = _env_tools(tmp_path)

    write_res = json.loads(await write_tool.ainvoke({"file": target, "updates": {"FOO": "bar"}}))
    assert "error" in write_res

    read_res = json.loads(await read_tool.ainvoke({"file": target}))
    assert "error" in read_res


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "updates",
    [
        {"BAD": "1\nopen('marker.txt','w').write('x')"},
        {"BAD": "1\r2"},
        {"BAD": "1\x002"},
        {"INVALID-KEY": "1"},
        {"1BAD": "1"},
        {"PYTHONPATH": "."},
        {"LD_PRELOAD": "/tmp/evil.so"},
        {"NODE_OPTIONS": "--require /tmp/evil.js"},
        {"BASH_ENV": "/tmp/evil.sh"},
        {"OCTOP_API_KEY": "override"},
    ],
)
async def test_write_env_file_rejects_dangerous_keys_and_values(
    tmp_path: Path,
    updates: dict[str, str],
) -> None:
    _, write_tool = _env_tools(tmp_path)

    res = json.loads(await write_tool.ainvoke({"file": ".env", "updates": updates}))
    assert "error" in res
    assert not (tmp_path / ".env").exists()
