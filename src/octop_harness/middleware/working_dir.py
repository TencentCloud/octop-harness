"""Tell the model which directory this invocation works in, outside graph state."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse

from octop_harness.middleware.runtime import current_configurable
from octop_harness.middleware.turn_note import insert_turn_note
from octop_harness.working_dir import turn_working_dir


class WorkingDirContextMiddleware(AgentMiddleware[Any, Any]):
    """Add the invocation's working directory to the turn note.

    The system prompt names the agent's workspace and stays cacheable. The
    note says where this invocation works instead, and which relative names
    still mean the workspace.
    """

    def __init__(self, *, language: str, workspace_dir: str, owned_names: Sequence[str]) -> None:
        self._language = language
        self._workspace_dir = workspace_dir
        self._owned_names = ", ".join(owned_names)

    def _with_working_dir(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        working_dir = turn_working_dir(current_configurable(request))
        if working_dir is None:
            return request
        path, workspace, names = working_dir.tool_root, self._workspace_dir, self._owned_names
        if self._language == "en":
            if working_dir.exists:
                note = (
                    f"[turn note]\nThis session works in {path}, not in the workspace named in the system prompt. "
                    "Shell commands run there, and relative filesystem paths start there. "
                    f"Your own files stay in your workspace {workspace}: in filesystem tools, relative paths "
                    f"that begin with {names} still resolve to the workspace; "
                    "in shell commands, reach them by absolute path. "
                    f"Use an absolute path under {path} for a project file with one of those names. "
                    "Tools other than the filesystem tools and execute still read and write the workspace."
                )
            else:
                note = (
                    f"[turn note]\nThis session asked to work in {path}, but that directory does not exist. "
                    f"This turn uses your workspace {workspace} instead. "
                    "Tell the user when the task depends on that directory."
                )
        elif working_dir.exists:
            note = (
                f"[本轮说明]\n本会话的工作目录是 {path}, 不是系统提示词里的工作区。"
                "Shell 命令在该目录执行, 文件工具的相对路径也从该目录解析。"
                f"你自己的文件仍在工作区 {workspace}: 文件工具里以 {names} 开头的相对路径仍解析到工作区; "
                "Shell 命令里请用绝对路径访问它们。"
                f"项目里的同名文件请用 {path} 下的绝对路径。"
                "文件工具和 execute 以外的工具仍读写工作区。"
            )
        else:
            note = (
                f"[本轮说明]\n本会话要求在 {path} 工作, 但该目录不存在。"
                f"本轮改用你的工作区 {workspace}。任务依赖该目录时请告知用户。"
            )
        return request.override(messages=insert_turn_note(request.messages, note))

    def wrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], ModelResponse[Any]]
    ) -> ModelResponse[Any]:
        return handler(self._with_working_dir(request))

    async def awrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]]
    ) -> ModelResponse[Any]:
        return await handler(self._with_working_dir(request))
