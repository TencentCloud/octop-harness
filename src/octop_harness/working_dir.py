"""The directory one invocation works in, carried in the graph config.

A caller such as an IDE session asks the agent to work in its project folder
(``ChatRequest.working_dir``). The agent resolves that once at dispatch and
stores it under :data:`WORKING_DIR_KEY`. Two places read it: the local shell
for its current directory, and the filesystem guard for the model's relative
paths. Everything else, including ``BackendWorkspace``, keeps resolving
against the agent's own workspace.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Double-underscore keys stay out of LangGraph checkpoint metadata.
WORKING_DIR_KEY = "__octop_working_dir"


@dataclass(frozen=True, slots=True)
class TurnWorkingDir:
    """The working directory as resolved for one invocation.

    ``path`` is the host directory. ``tool_root`` is the same directory as the
    filesystem tools address it, which differs when the backend mounts a
    directory as its ``/``. ``exists`` is false when the directory was missing
    at dispatch. An invocation refuses a directory that does not exist.
    """

    path: str
    tool_root: str
    exists: bool

    def as_config(self) -> dict[str, Any]:
        """Plain values, so the graph config stays serializable."""
        return {"path": self.path, "tool_root": self.tool_root, "exists": self.exists}


def turn_working_dir(configurable: Any) -> TurnWorkingDir | None:
    """Read the working directory from a graph ``configurable`` mapping."""
    value = configurable.get(WORKING_DIR_KEY) if isinstance(configurable, dict) else None
    if not isinstance(value, dict):
        return None
    path, tool_root = value.get("path"), value.get("tool_root")
    if not isinstance(path, str) or not path or not isinstance(tool_root, str) or not tool_root:
        return None
    return TurnWorkingDir(path=path, tool_root=tool_root, exists=value.get("exists") is True)


def current_working_dir() -> TurnWorkingDir | None:
    """The working directory of the graph run this code is executing in, if any.

    LangGraph copies the run's config into the worker threads it starts for
    tools, so this also answers there. Outside a graph run it is ``None``.
    """
    from langgraph.config import get_config

    try:
        config = get_config()
    except RuntimeError:
        return None
    return turn_working_dir(config.get("configurable")) if isinstance(config, dict) else None


def backend_working_dir_problem(backend: Any) -> str | None:
    """Why an agent on *backend* cannot work in a host directory; ``None`` when it can.

    Only a backend whose file tools and shell both act on the host filesystem
    qualifies: ``FilesystemBackend`` (no shell) and ``HarnessLocalShellBackend``,
    also as the default of a composite. Sandboxes, the bubblewrap jail and
    remote stores address their own filesystem. Any other shell backend would
    keep running commands in its own directory.
    """
    from deepagents.backends import CompositeBackend, FilesystemBackend
    from deepagents.backends.protocol import SandboxBackendProtocol

    from octop_harness.backends.bwrap_shell import BubbledLocalShellBackend
    from octop_harness.backends.local_shell import HarnessLocalShellBackend
    from octop_harness.backends.workspace import is_cloud_storage_backend

    leaf = backend
    while isinstance(leaf, CompositeBackend):
        leaf = leaf.default
    problem: str | None = None
    if is_cloud_storage_backend(leaf):
        problem = "the agent's files are in remote storage"
    elif getattr(leaf, "sandbox_fs", False):
        problem = "the agent's files and commands are in a sandbox"
    elif isinstance(leaf, BubbledLocalShellBackend) or getattr(leaf, "virtual_tool_root", False):
        problem = "the agent's shell runs in a jail"
    elif isinstance(leaf, HarnessLocalShellBackend):
        problem = None
    elif not isinstance(leaf, FilesystemBackend):
        problem = "the agent's files are not on the host filesystem"
    elif isinstance(leaf, SandboxBackendProtocol):
        problem = "the agent's shell cannot run in a per-session directory"
    return f"{problem} ({type(leaf).__name__})" if problem else None


__all__ = [
    "WORKING_DIR_KEY",
    "TurnWorkingDir",
    "backend_working_dir_problem",
    "current_working_dir",
    "turn_working_dir",
]
