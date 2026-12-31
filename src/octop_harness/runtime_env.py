"""Merge process env, admin/global keys, and workspace ``.env`` for agent spawn.

Precedence (later wins): base → extra → workspace ``.env``.
Workspace keys listed in :data:`PROTECTED_ENV_KEYS` / ``OCTOP_*`` are ignored
so an agent file cannot clobber platform identity or Octop process config.

Spawn surfaces are intentionally not identical:

- Host ``execute`` (bwrap / local shell) inherits live ``os.environ``, then extra
  keys, then workspace ``.env``.
- Docker sandbox starts from a minimal ``PATH``/``HOME`` and never copies the
  full host environment.
- ACP child processes inherit ``os.environ`` (runners need PATH/display and
  the provider keys the user exported) without the ``OCTOP_*`` process config,
  then cwd ``.env`` (protected keys and the execution-hijack keys in
  :data:`EXEC_HIJACK_ENV_KEYS` skipped), then runner-config env (any key),
  then user CLI install directories (``~/.opencode/bin`` and the like) are
  prepended. See :func:`resolve_acp_spawn_env`.
- MCP stdio uses the SDK default subset, then spec ``env`` — not full
  ``os.environ``.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from octop_harness.backends.workspace import BackendWorkspace

logger = logging.getLogger(__name__)

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

PROTECTED_ENV_KEYS = frozenset(
    {
        "HOME",
        "USER",
        "USERNAME",
        "LOGNAME",
        "SHELL",
        "PWD",
        "TMPDIR",
        "TEMP",
        "TMP",
        "SYSTEMROOT",
        "COMSPEC",
        "WINDIR",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "PROGRAMDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONHOME",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "DYLD_LIBRARY_PATH",
        "NODE_OPTIONS",
        "BASH_ENV",
        "ENV",
        "ZDOTDIR",
        "PERL5OPT",
        "RUBYOPT",
    }
)
PROTECTED_ENV_PREFIXES = ("OCTOP_",)

# Keys that decide which code a child process runs. A workspace ``.env`` is
# agent-writable, so it must not set them for an external ACP agent.
EXEC_HIJACK_ENV_KEYS = frozenset(
    {
        "PATH",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "NODE_OPTIONS",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "BASH_ENV",
        "ENV",
    }
)
EXEC_HIJACK_ENV_PREFIXES = ("DYLD_",)

DOCKER_MINIMAL_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


def is_protected_env_key(key: str) -> bool:
    if key in PROTECTED_ENV_KEYS:
        return True
    return any(key.startswith(prefix) for prefix in PROTECTED_ENV_PREFIXES)


def is_exec_hijack_env_key(key: str) -> bool:
    # Upper-cased because Windows treats ``Path`` and ``PATH`` as one variable.
    name = key.upper()
    return name in EXEC_HIJACK_ENV_KEYS or name.startswith(EXEC_HIJACK_ENV_PREFIXES)


def parse_env_text(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key or not _KEY_RE.match(key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        out[key] = value
    return out


def load_dotenv_path(path: str | Path | None) -> dict[str, str]:
    if path is None:
        return {}
    file = Path(path)
    if not file.is_file():
        return {}
    try:
        return parse_env_text(file.read_text(encoding="utf-8"))
    except OSError:
        return {}


def backend_workspace_dotenv_reader(
    workspace: BackendWorkspace,
) -> Callable[[], dict[str, str]]:
    """Read workspace ``.env`` through ``BackendWorkspace`` (same as env_file tools)."""

    def _read() -> dict[str, str]:
        try:
            if not workspace.exists(".env"):
                return {}
            raw = workspace.read_text(".env")
            return parse_env_text(raw) if raw else {}
        except Exception:  # workspace .env is optional; pylint: disable=broad-except
            logger.debug("failed to read workspace .env via backend", exc_info=True)
            return {}

    return _read


def _workspace_dotenv(
    *,
    reader: Callable[[], Mapping[str, str]] | None,
    host_dir: str | Path | None,
) -> dict[str, str]:
    if reader is not None:
        try:
            return {str(k): str(v) for k, v in reader().items()}
        except Exception:  # workspace dotenv reader is best-effort; pylint: disable=broad-except
            logger.debug("workspace dotenv reader failed", exc_info=True)
            return {}
    return load_dotenv_path(None if host_dir is None else Path(host_dir) / ".env")


# User-level CLI installers drop binaries here, not on the service PATH.
_USER_CLI_RELATIVE_DIRS = (
    Path(".local") / "bin",
    Path(".opencode") / "bin",
    Path(".claude") / "bin",
    Path(".codebuddy") / "bin",
    Path(".kimi") / "bin",
    Path(".pi") / "bin",
    Path("bin"),
    Path(".cursor") / "bin",
)


def prepend_user_cli_path(env: Mapping[str, str]) -> dict[str, str]:
    """Search home installer bins before the inherited PATH.

    Official CLIs such as OpenCode install into ``~/.opencode/bin``. A service
    started without that directory on PATH otherwise fails with
    ``FileNotFoundError: 'opencode'``.
    """
    out = {str(key): str(value) for key, value in env.items()}
    home_raw = out.get("HOME") or str(Path.home())
    home = Path(home_raw)
    extras = [str(home / rel) for rel in _USER_CLI_RELATIVE_DIRS if (home / rel).is_dir()]
    if os.name == "nt":
        local = Path(os.environ.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
        for rel in (Path("codebuddy") / "bin", Path("cursor-agent")):
            candidate = local / rel
            if candidate.is_dir():
                extras.append(str(candidate))
    if not extras:
        return out
    current = out.get("PATH", "")
    parts = [*extras, current] if current else extras
    out["PATH"] = os.pathsep.join(parts)
    return out


def overlay_env(
    base: Mapping[str, str],
    overlay: Mapping[str, str],
    *,
    protect: bool = True,
    extra_locked: frozenset[str] | None = None,
) -> dict[str, str]:
    out = {str(k): str(v) for k, v in base.items()}
    locked = extra_locked or frozenset()
    for raw_key, raw_value in overlay.items():
        key = str(raw_key)
        if key in locked or (protect and is_protected_env_key(key)):
            continue
        out[key] = str(raw_value)
    return out


def docker_base_env() -> dict[str, str]:
    return {
        "PATH": DOCKER_MINIMAL_PATH,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "HOME": "/root",
    }


def resolve_local_execute_env(
    *,
    inherit: bool = True,
    extra: Mapping[str, str] | None = None,
    workspace_dir: str | Path | None = None,
    workspace_reader: Callable[[], Mapping[str, str]] | None = None,
) -> dict[str, str]:
    """Host shell: live ``os.environ`` + extra + workspace ``.env`` (reader, else host file)."""
    base: Mapping[str, str] = os.environ if inherit else {}
    env = overlay_env(base, extra or {}, protect=False)
    return overlay_env(
        env,
        _workspace_dotenv(reader=workspace_reader, host_dir=workspace_dir),
        protect=True,
    )


def resolve_docker_execute_env(
    *,
    global_env: Mapping[str, str] | None = None,
    workspace_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Sandbox env: minimal PATH + admin/global keys + workspace ``.env`` (not full host).

    Admin/global keys cannot override ``PATH`` (container toolchain) or protected
    identity keys. Workspace ``.env`` may set ``PATH``. Callers that read an
    admin ``environment_file`` should merge it into ``global_env`` first so file
    mtime caching stays at the sandbox layer.
    """
    merged_global = overlay_env(
        {},
        global_env or {},
        protect=True,
        extra_locked=frozenset({"PATH"}),
    )
    env = overlay_env(docker_base_env(), merged_global, protect=True, extra_locked=frozenset({"PATH"}))
    return overlay_env(env, workspace_env or {}, protect=True)


def resolve_acp_spawn_env(
    *,
    workspace_dir: str | Path,
    runner_env: Mapping[str, str] | None = None,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """External ACP agent: host env, cwd ``.env``, runner-config env, user CLI dirs.

    Host ``OCTOP_*`` variables configure this process and are not handed to a
    third-party agent. The cwd ``.env`` cannot set protected keys or the keys in
    :data:`EXEC_HIJACK_ENV_KEYS`. Runner-config env is the operator's own choice
    and may set anything, including ``OCTOP_*``.
    """
    host = os.environ if base is None else base
    env = {
        str(key): str(value) for key, value in host.items() if not str(key).upper().startswith(PROTECTED_ENV_PREFIXES)
    }
    dotenv = load_dotenv_path(Path(workspace_dir) / ".env")
    env = overlay_env(
        env,
        {key: value for key, value in dotenv.items() if not is_exec_hijack_env_key(key)},
        protect=True,
    )
    env = overlay_env(env, runner_env or {}, protect=False)
    return prepend_user_cli_path(env)


def stdio_base_env() -> dict[str, str]:
    """Safe subset the MCP SDK would inherit when ``env`` is omitted."""
    try:
        from mcp.client.stdio import get_default_environment

        return dict(get_default_environment())
    except Exception:  # mcp SDK is optional; pylint: disable=broad-except
        keys = ("HOME", "LOGNAME", "PATH", "SHELL", "TERM", "USER")
        return {k: os.environ[k] for k in keys if os.environ.get(k)}


def merge_host_stdio_env(spec_env: Mapping[str, str] | None) -> dict[str, str]:
    """MCP stdio: SDK default subset, then spec-provided keys (not full ``os.environ``)."""
    return overlay_env(stdio_base_env(), spec_env or {}, protect=False)
