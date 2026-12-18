"""Regression tests for peer-tool identity when the run config loses it.

``_tool_ctx`` used to raise ``missing configurable.agent_id`` whenever the
ambient LangGraph run config carried no identity. That config is rebuilt from
several places (a request whose extra ``configurable`` holds an explicit
``None``, a resume without a retained request scope), and the failure was
intermittent: some peer calls in a turn worked, others raised.

The fix keeps the identity at the source and gives the peer tools a fallback
bound at build time. These tests pin both halves.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langgraph.config import var_child_runnable_config

from octop_harness.config import HarnessAgentConfig, ProviderConfig
from octop_harness.manager import HarnessAgentManager
from octop_harness.request import ChatRequest
from octop_harness.teams.tools import _tool_ctx, build_team_tools


@contextmanager
def _configurable(**kwargs: Any):
    """Put *kwargs* in the ambient run config, as a real turn would."""
    token = var_child_runnable_config.set({"configurable": kwargs})
    try:
        yield
    finally:
        var_child_runnable_config.reset(token)


def _config(tmp_path: Path, name: str) -> HarnessAgentConfig:
    return HarnessAgentConfig(
        workspace_dir=tmp_path,
        providers=[
            ProviderConfig(
                id="openai",
                base_url="https://api.openai.com/v1",
                api_key="sk-test",
                models=[],
            )
        ],
        name=name,
    )


def _mgr(tmp_path: Path) -> HarnessAgentManager:
    mock_agent = MagicMock()
    mock_agent.init_workspace.return_value = MagicMock()
    with patch("octop_harness.manager.HarnessAgent", return_value=mock_agent):
        mgr = HarnessAgentManager()
        mgr.create_agent(_config(tmp_path, "main"), agent_id="main", metadata={"user_id": 7})
        mgr.create_agent(
            _config(tmp_path / "b", "data-analyst"),
            agent_id="peer-b",
            metadata={"user_id": 7},
        )
        return mgr


# --- request identity -------------------------------------------------------


def test_to_runnable_config_keeps_agent_id_when_configurable_holds_none() -> None:
    """An explicit ``None`` in the extra ``configurable`` must not drop identity."""
    req = ChatRequest(
        messages="hello",
        agent_id="X8333B",
        user="7",
        configurable={"agent_id": None, "user": None},
    )
    configurable = req.to_runnable_config()["configurable"]
    assert configurable["agent_id"] == "X8333B"
    assert str(configurable["user"]) == "7"


def test_to_runnable_config_injects_identity_for_a_plain_request() -> None:
    req = ChatRequest(messages="hello", agent_id="X8333B", user="7")
    configurable = req.to_runnable_config()["configurable"]
    assert configurable["agent_id"] == "X8333B"
    assert str(configurable["user"]) == "7"


# --- peer tool identity fallback --------------------------------------------


def test_tool_ctx_falls_back_to_the_bound_identity() -> None:
    """A config without identity must still address the owning seat."""
    with _configurable():
        agent_id, user_id, _session_key, _thread_id = _tool_ctx("X8333B", 7)
    assert agent_id == "X8333B"
    assert str(user_id) == "7"


def test_tool_ctx_prefers_the_ambient_identity() -> None:
    """The ambient config always wins over the bound fallback."""
    with _configurable(agent_id="MAIN", user="9"):
        agent_id, user_id, _session_key, _thread_id = _tool_ctx("X8333B", 7)
    assert agent_id == "MAIN"
    assert str(user_id) == "9"


def test_tool_ctx_still_raises_without_any_identity() -> None:
    """The failure must not become silent."""
    with (
        _configurable(),
        pytest.raises(ValueError, match=r"missing configurable\.agent_id"),
    ):
        _tool_ctx()


# --- owner id lookup --------------------------------------------------------


def test_agent_user_id_resolves_the_owner_from_the_registry(tmp_path: Path) -> None:
    team = _mgr(tmp_path).team
    assert team.agent_user_id("main") == 7
    assert team.agent_user_id("peer-b") == 7
    assert team.agent_user_id("nobody") is None
    assert team.agent_user_id(None) is None


def test_peer_tools_are_built_with_a_bound_fallback(tmp_path: Path) -> None:
    """The tools carry the fallback, so a lost config cannot strand a turn."""
    mgr = _mgr(tmp_path)
    tools = build_team_tools(mgr.team, default_agent_id="main", default_user=7)
    assert {tool.name for tool in tools} == {"agent_list", "ask_agent"}
    with _configurable():
        agent_id, user_id, _s, _t = _tool_ctx("main", 7)
    assert agent_id == "main"
    assert str(user_id) == "7"
