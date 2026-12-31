# Source Rules (`src/`)

Scoped rules for `src/octop_harness/`. Supplements root [AGENTS.md](../AGENTS.md).

## Key Invariants

- **Every source file** uses `from __future__ import annotations`.
- **Layers (bottom-up):** L0 `backends/utils.py` → L1 `backends/workspace.py` (`BackendWorkspace`) → L2 `middleware/*`, `builtin/tools/*`, `init.py`, `builtin/_sync.py` → L3 `agent.py`. Reverse imports are forbidden.
- **L1 workspace I/O:** Agent-visible content goes through `agent.workspace` (`BackendWorkspace`) only. Local runtime persistence (memory DB, `sessions/` JSONL, `checkpoints.sqlite`, logs) is the explicit exception.
- **Strict lazy imports:** Optional SDKs (`mss`, `langchain_tavily`, `qcloud_cos`, …) are imported only at call time. Exempt `PLC0415` in `pyproject.toml` per-file-ignores — never inline `# noqa: PLC0415`.
- **Config & presets:** `HarnessAgentConfig` is frozen (update `to_dict`/`from_dict` when adding fields); `ProviderConfig.id` is required positional; provider presets live in `providers/provider_template.json`.
- **Public API:** Add new exports to `__all__` in `__init__.py` with docstring, tests, and README mention. Avoid `from octop_harness import __version__` inside `init.py` (use `octop_harness._version`).
- **Naming:** `snake_case` for Python modules/tools, `kebab-case` for `builtin/skills/*/` dirs, `PascalCase` for classes.

## Where to Look

| Question | Location |
|----------|----------|
| Construct / call an agent | `agent.py`, `manager.py`, `registry.py` |
| Workspace init / seeds / skills | `init.py`, `builtin/templates.py`, `builtin/_sync.py` |
| Backends & path rules | `backends/__init__.py`, `backends/utils.py`, `backends/workspace.py` |
| Provider presets / LLM factory | `providers/provider_template.json`, `llm/` |
| Middleware / tools / plugins | `middleware/`, `builtin/tools/`, `plugins/` |
| Teams / subagents / ACP | `teams/`, `subagents/`, `acp/` |
| Config / CLI | `config/`, `cli/main.py`, `cli/commands/*_cmd.py` |

Deep dives: [architecture.md](../docs/dev/architecture.md), [workspace-and-backends.md](../docs/dev/workspace-and-backends.md), [pitfalls-and-testing.md](../docs/dev/pitfalls-and-testing.md).
