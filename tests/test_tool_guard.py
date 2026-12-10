"""Tests for octop_harness.security.tool_guard."""

from __future__ import annotations

from octop_harness.security.models import SecurityPolicy
from octop_harness.security.tool_guard import ToolGuardEngine


def test_guard_blocks_rm_rf_root() -> None:
    engine = ToolGuardEngine(enabled=True, mode="block")
    result = engine.guard("bash", {"command": "rm -rf /"})
    assert result is not None
    assert not result.is_safe
    assert engine.should_block(result)


def test_guard_allows_safe_ls() -> None:
    engine = ToolGuardEngine(enabled=True, mode="block")
    result = engine.guard("bash", {"command": "ls -la"})
    assert result is not None
    assert result.is_safe
    assert not engine.should_block(result)


def test_guard_warn_mode_does_not_block() -> None:
    engine = ToolGuardEngine(enabled=True, mode="warn")
    result = engine.guard("bash", {"command": "rm -rf /"})
    assert result is not None
    assert not result.is_safe
    assert not engine.should_block(result)


def test_guard_require_approval_mode_blocks_medium_and_above() -> None:
    engine = ToolGuardEngine(enabled=True, mode="require_approval")
    result = engine.guard("bash", {"command": "rm -rf /"})
    assert result is not None
    assert not result.is_safe
    assert engine.should_block(result)


def test_build_tool_guard_hitl_request_shape() -> None:
    engine = ToolGuardEngine(enabled=True, mode="require_approval")
    result = engine.guard("bash", {"command": "rm -rf /"})
    assert result is not None
    from octop_harness.security.tool_guard.engine import build_tool_guard_hitl_request

    payload = build_tool_guard_hitl_request(result)
    assert payload["action_requests"][0]["name"] == "bash"
    assert payload["action_requests"][0]["args"] == {"command": "rm -rf /"}
    assert "requires approval" in payload["action_requests"][0]["description"].lower()
    assert payload["review_configs"][0]["allowed_decisions"] == ["approve", "reject"]


def test_security_policy_applies_tool_guard() -> None:
    from octop_harness.config import HarnessAgentConfig

    policy = SecurityPolicy.defaults()
    cfg = HarnessAgentConfig(name="demo", workspace_dir="/tmp/demo")
    applied = policy.apply_to_config(cfg)
    assert applied.tool_guard_enabled is True
    assert applied.tool_guard_mode == "warn"


def test_tool_guard_round_trip_dict() -> None:
    policy = SecurityPolicy.from_dict({"tool_guard": {"enabled": False, "mode": "warn"}})
    assert policy.tool_guard.enabled is False
    assert policy.tool_guard.mode == "warn"
    restored = SecurityPolicy.from_dict(policy.to_dict())
    assert restored.tool_guard.enabled is False
    assert restored.tool_guard.mode == "warn"


def test_readonly_shell_command_accepts_plain_reads() -> None:
    from octop_harness.security.tool_guard import is_readonly_shell_command

    assert is_readonly_shell_command("ls -la")
    assert is_readonly_shell_command("cat README.md")
    assert is_readonly_shell_command("git status --short")
    assert is_readonly_shell_command("rg TODO src")
    assert is_readonly_shell_command("find . -name '*.py'") is False  # glob char is not plain


def test_readonly_shell_command_rejects_writes_and_chains() -> None:
    from octop_harness.security.tool_guard import is_readonly_shell_command

    assert is_readonly_shell_command("ls; rm -rf /") is False
    assert is_readonly_shell_command("cat a > b") is False
    assert is_readonly_shell_command("ls | wc -l") is False
    assert is_readonly_shell_command("echo $(whoami)") is False
    assert is_readonly_shell_command("find . -delete") is False
    assert is_readonly_shell_command("find . -exec rm {} +") is False
    assert is_readonly_shell_command("git branch new-topic") is False
    assert is_readonly_shell_command("python script.py") is False
    assert is_readonly_shell_command("FOO=bar ls") is False
    assert is_readonly_shell_command("") is False
    assert is_readonly_shell_command(None) is False


def test_list_guard_rule_catalog_nonempty() -> None:
    from octop_harness.security.tool_guard import list_guard_rule_catalog

    catalog = list_guard_rule_catalog()
    assert len(catalog) >= 10
    first = catalog[0]
    assert "id" in first
    assert "patterns" in first
    assert "severity" in first


HEREDOC_MV_ASSIGN = (
    # Issue #349's exact repro: JS body assigns a variable named mv (spaced form).
    "cat > strat.mjs <<'EOF'\n"
    "const rows = objs.map(o => ({...}));\n"
    "const mv = rows.reduce((s,r)=>s+r.vz,0)/rows.length;\n"
    "EOF"
)


def _finding_rule_ids(engine: ToolGuardEngine, command: str) -> set[str]:
    result = engine.guard("bash", {"command": command})
    return {f.rule_id for f in result.findings}


def test_guard_allows_mv_assignment_in_heredoc_script() -> None:
    """Issue #349: mv / rm / del assignments (compact and spaced) in heredoc JS body are not commands."""
    engine = ToolGuardEngine(enabled=True, mode="block")
    assert "TOOL_CMD_DANGEROUS_MV" not in _finding_rule_ids(engine, HEREDOC_MV_ASSIGN)
    assert "TOOL_CMD_DANGEROUS_RM" not in _finding_rule_ids(
        engine,
        "cat > cleanup.js <<'EOF'\n"
        "let rm=items.length;\n"
        "let rm = items.length;\n"
        "let del=rows[0];\n"
        "let del = rows[0];\n"
        "EOF",
    )


def test_guard_allows_mv_assignment_without_heredoc() -> None:
    """Assignment forms (compact mv= and spaced mv =) outside a heredoc are not the command."""
    engine = ToolGuardEngine(enabled=True, mode="block")
    assert "TOOL_CMD_DANGEROUS_MV" not in _finding_rule_ids(engine, "let mv=1")
    assert "TOOL_CMD_DANGEROUS_MV" not in _finding_rule_ids(engine, "let mv = 1")
    assert "TOOL_CMD_DANGEROUS_MV" not in _finding_rule_ids(engine, "echo 'mv=1'")
    assert "TOOL_CMD_DANGEROUS_RM" not in _finding_rule_ids(engine, "echo rm=1")
    assert "TOOL_CMD_DANGEROUS_RM" not in _finding_rule_ids(engine, "rm = x")
    assert "TOOL_CMD_DANGEROUS_RM" not in _finding_rule_ids(engine, "del = y")
    assert "TOOL_CMD_DANGEROUS_RM" not in _finding_rule_ids(engine, "Remove-Item=1")
    assert "TOOL_CMD_DANGEROUS_RM" not in _finding_rule_ids(engine, "Remove-Item = z")


def test_guard_still_flags_real_invocations() -> None:
    """Genuine invocations keep matching, including env-prefix form."""
    engine = ToolGuardEngine(enabled=True, mode="block")
    # mv / rm / del / Remove-Item as a command
    assert "TOOL_CMD_DANGEROUS_MV" in _finding_rule_ids(engine, "mv a b")
    assert "TOOL_CMD_DANGEROUS_MV" in _finding_rule_ids(engine, "mv ./a ./b")
    assert "TOOL_CMD_DANGEROUS_MV" in _finding_rule_ids(engine, "sudo mv a b")
    assert "TOOL_CMD_DANGEROUS_MV" in _finding_rule_ids(engine, "FOO=1 mv a b")
    assert "TOOL_CMD_DANGEROUS_MV" in _finding_rule_ids(engine, "mv a b; ls")
    assert "TOOL_CMD_DANGEROUS_RM" in _finding_rule_ids(engine, "rm -rf x")
    assert "TOOL_CMD_DANGEROUS_RM" in _finding_rule_ids(engine, "rm x")
    assert "TOOL_CMD_DANGEROUS_RM" in _finding_rule_ids(engine, "sudo rm x")
    assert "TOOL_CMD_DANGEROUS_RM" in _finding_rule_ids(engine, "rm x; echo done")
    assert "TOOL_CMD_DANGEROUS_RM" in _finding_rule_ids(engine, "cmd1 || rm x")
    assert "TOOL_CMD_DANGEROUS_RM" in _finding_rule_ids(engine, "rmfile x && rm y")
    assert "TOOL_CMD_DANGEROUS_RM" in _finding_rule_ids(engine, "Remove-Item foo.txt")
    assert "TOOL_CMD_DANGEROUS_RM" in _finding_rule_ids(engine, "Remove-Item -Recurse foo")
    assert "TOOL_CMD_DANGEROUS_RM" in _finding_rule_ids(engine, "echo a && del file.txt")
    assert "TOOL_CMD_DANGEROUS_RM" in _finding_rule_ids(engine, "cmd1 | del x")


def test_guard_still_flags_rhs_reference() -> None:
    """Known limitation (#349): 'const y = mv;' (mv on the RHS, not an assignment) still matches.

    Root fix needs command-position anchoring or heredoc-body stripping; this change only
    covers the assignment forms where cmd is on the left of '='.
    """
    engine = ToolGuardEngine(enabled=True, mode="block")
    assert "TOOL_CMD_DANGEROUS_MV" in _finding_rule_ids(engine, "const y = mv")
    assert "TOOL_CMD_DANGEROUS_RM" in _finding_rule_ids(engine, "echo rm")
