# Architecture & Module Boundaries (`octop-harness`)

Detailed layout, layering, and library conventions for `octop-harness`. See root [AGENTS.md](../../AGENTS.md) for non-negotiables.

## Package Layout

```
src/octop_harness/
├── __init__.py             # Public exports + type stubs + lazy load of HarnessAgent / Workspace
├── _version.py             # Resolve [project].version from pyproject.toml via importlib.metadata
├── agent.py                # HarnessAgent (construct + invoke/stream + init())
├── manager.py              # HarnessAgentManager + multi-agent orchestration + team subsystem
├── registry.py             # In-memory agent registry (AgentEntry + storage CRUD)
├── request.py              # ChatRequest (messages/thread_id/user/source/...)
├── config/                 # HarnessAgentConfig + ProviderConfig + ModelConfig + env parsing
├── init.py                 # init_workspace + InitResult (workspace seeding)
├── backends/               # Backend string / dict → BackendProtocol instance
│   ├── workspace.py        # BackendWorkspace: L1 agent-storage facade
│   └── utils.py            # Path rules + backend I/O helpers + materialize_storage_path
├── llm/                    # ChatModelFactory (ProviderConfig → BaseChatModel) + model routing
├── middleware/             # SessionLogger / PII / memory / media offload, etc.
├── memory/                 # MemoryRuntime (octop-memory adapter)
├── media/                  # Vendor-agnostic media generation (BaseMediaProvider + builtins)
├── plugins/                # Plugin system (manifest / loader / registry / tools / context)
├── providers/              # provider_template.json (presets) + load_provider_templates()
├── protocols/              # Chat protocol registry (discover / resolve implementations)
├── security/               # Policy models (FilesystemPolicy / HitlPolicy / SSRF) + tool_guard
├── skills/                 # Skill catalog and metadata helpers
├── slash/                  # Runtime slash commands (stop / skills / model)
├── subagents/              # Workspace subagent loading and catalog
├── teams/                  # Optional inbox-driven agent-to-agent collaboration
├── acp/                    # ACP (Agent Client Protocol) external-agent integration
├── observability/          # Optional observability (langfuse) + runtime logging
├── context_usage.py        # Context-window usage estimate / persistence
├── compaction.py           # Forced session compaction (SummarizationMiddleware offload + summary)
├── messages.py / usage.py  # Message parsing / token-usage normalization
├── runtime_env.py          # Process env + global keys + workspace .env merge
├── mcp.py                  # MCP server config merge + tool loading
├── cli/                    # Optional CLI (main / commands / agents / config / providers / repl / ui)
└── builtin/
    ├── _sync.py            # Sync builtin/skills/* into workspace/_builtin_skills/
    ├── templates.py        # Pure read layer for packaged builtin/ resources
    ├── md_files/           # User workspace templates (en/ zh/)
    ├── agents/             # Built-in workspace subagent defs (en/ zh/, YAML frontmatter + system_prompt)
    ├── skills/             # Built-in skills (en/ zh/, synced at startup)
    └── tools/              # Built-in tools (current_time / web_fetch / send_file / screenshot / web_search/*)

tests/                      # pytest, one-to-one with src modules
examples/                   # End-to-end runnable demos (numbered)
multi_agent_demo/           # Multi-agent example configs
```

## Change-Mapping Cheat Sheet

| To change… | Look at… |
|------------|----------|
| Public API (constructor / fields) | `agent.py` / `config/` / `request.py` |
| Multi-agent register / route / cancel | `manager.py` / `registry.py` |
| New built-in tool | `builtin/tools/*.py` + `builtin/tools/__init__.py` |
| New built-in skill | `builtin/skills/{en,zh}/<name>/SKILL.md` |
| New backend | `backends/__init__.py` (register) + `backends/<name>.py` (implement) |
| Paths / backend storage | `backends/utils.py` / `backends/workspace.py` |
| Config serialization | `config/` |
| Startup behavior | `HarnessAgent.__init__` assembly in `agent.py` |
| Provider preset list | `providers/provider_template.json` |
| CLI subcommands | `cli/commands/*_cmd.py` + `cli/main.py` |

## Module Boundaries

### Layers (bottom-up; reverse imports are forbidden)

| Layer | Module | Owns |
|-------|--------|------|
| L0 | `backends/utils.py` | Low-level I/O helpers (`backend_write_force`, etc.); `materialize_storage_path` escape hatch |
| L1 | `backends/workspace.py` (`BackendWorkspace`) | The **only** I/O facade for **agent-visible / agent-used workspace content** inside harness |
| L2 | `middleware/*`, `builtin/tools/*`, `init.py`, `builtin/_sync.py` | Business / seed logic; L1 content goes only through `BackendWorkspace`; runtime persistence may hit local FS / DB as an explicit exception |
| L3 | `agent.py` | Assembly; `config` parses path fragments and does not do I/O itself |

### Which Path to Use

| Caller | Entry | Notes |
|--------|-------|-------|
| Internal L1 content (init, bootstrap, skills, media, bound send_file, catalogs, …) | `agent.workspace` / `BackendWorkspace` | **Required** |
| LLM tools (`read_file` / `write_file`) | `agent.backend` | deepagents protocol; interpreted by the backend's `virtual_mode` / `root_dir` |
| Local runtime persistence (memory DB, `sessions/` JSONL, `checkpoints.sqlite`) | `Path` / `open()` / DB drivers, default under `workspace_dir` | Explicit exception: real OS fds, locks, append, or rotation — not via `BackendWorkspace` |
| Runtime diagnostic logs (`octop_harness.*`) | `Path` / logging handlers, default `~/.octop-harness/logs` | App-level `HarnessAgentManager(log_dir=…)` / `setup_logging`; shared across agents with `[agent=…]` |
| CLI global config (`~/.octop-harness/`) | Local FS | Not part of the agent workspace |

"Agent content" here means templates, bootstrap, skills, media, send-file materialize targets, and other workspace content used by the agent / LLM. Those reads and writes go through `BackendWorkspace` only — never direct `Path` / `open()`. Do not bypass `BackendWorkspace` for L1 content with `Path(workspace_dir).read_text()` / `open()`. This ban does **not** extend to the local runtime-persistence rows in the table above.

## Library vs Application

- **May add:** thin wrappers on deepagents, public APIs, optional backends / tools / skills, serialization.
- **Must not add:** HTTP server, local database, cron daemon, vector-memory persistence, UI, login / user management. Those belong in hosts such as `Octop`.

## Default-Value Philosophy

- **Zero-deps first:** core `pip install octop-harness` ships no optional packages; heavy deps (`mss`, `langchain-tavily`, …) go through `[extras]`.
- **Fail-soft for UX, not for checks:** fail-soft applies to startup / call-time user experience, not mypy / lint. Missing backend extras should error clearly and tell the user what to install; tests and type checks stay strict.
- **User edits are sacred:** `init()` does not overwrite existing files by default; `overwrite=True` force-refreshes. Wipe-and-replace of `builtin/skills` runs only when the version stamp differs.

## Naming

- Tool functions / modules / files / packages: `snake_case`; no hyphens.
- Skill directories: `kebab-case` (`skill-creator/`, `web-search/`) — de facto Anthropic-ecosystem standard; enumerate with `importlib.resources.files(...).iterdir()` (`Traversable` does not require a valid Python package name).
- Classes: `PascalCase` (`HarnessAgent`, `InitResult`).

## Strict Lazy Imports

- Optional SDKs (`mss`, `langchain_tavily`, `qcloud_cos`, …) are imported **only at call time**, never at module top level.
- Exempt `PLC0415` with ruff per-file-ignore; do not use inline `# noqa` (it conflicts with per-file-ignore and triggers `RUF100`).
- Follow the existing comment pattern in `[tool.ruff.lint.per-file-ignores]` in `pyproject.toml`.
