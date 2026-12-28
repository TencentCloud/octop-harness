# AGENTS.md

Working handbook for AI coding agents in **`octop-harness`** — a published Python 3.12+ library wrapping LangChain Deep Agents for production agent runtimes (`ruff`, `mypy --strict`, `pytest`, `uv`).

> This file is **how to change this repo**. `src/octop_harness/builtin/md_files/AGENTS.md` (shipped inside the library for end-user workspaces) is **how to use the agent it creates** — do not mix them.

## What This Is

`octop-harness` is a **library, not an application**. Hosts such as `Octop` assemble HTTP servers, databases, cron, login/users, UI, and vector-memory persistence on top of it — do **not** add those concerns here.

## Hard Boundaries & Non-Negotiables

- **Every source file** starts with `from __future__ import annotations`.
- **Strict layer direction:** L0 `backends/utils.py` → L1 `backends/workspace.py` (`BackendWorkspace`) → L2 `middleware/*`, `builtin/tools/*`, `init.py`, `builtin/_sync.py` → L3 `agent.py`.
- **L1 content I/O:** Agent-visible workspace content goes through `agent.workspace` (`BackendWorkspace`) only — never raw `Path` / `open()`. (Local runtime persistence — memory DB, JSONL transcripts, checkpoints, logs — is an explicit exception.)
- **Zero-deps core & strict lazy imports:** Optional SDKs (`mss`, `langchain_tavily`, `qcloud_cos`, …) go in `[extras]` and are imported only at call time. Exempt `PLC0415` in `pyproject.toml` per-file-ignores — never inline `# noqa: PLC0415`.
- **No secrets** in code, docs, tests, or `pyproject.toml` (use `"sk-xxx"` placeholders). Do not disable PII Middleware in demos unless that is the demo's purpose.
- **No duplicated domain logic** in `cli/*_cmd.py` (CLI uses `CliAgentManager`, not `HarnessAgentManager` directly).

## Commands & Verification

| Purpose | Command |
|---------|---------|
| Enable pre-commit hook (once per clone) | `make install-hooks` |
| Full ship bar | `make all` (`format` + `lint` + `typecheck` + `test`) |
| Format / lint / typecheck | `make format` / `make lint` / `make typecheck` (`mypy --strict`) |
| Tests / single test | `make test` / `pytest tests/test_init.py::TestInitWorkspace::test_idempotent_second_call_skips -xvs` |
| Install dev / all extras | `make install` (`uv sync --group dev`) / `uv sync --all-extras` |
| Build wheel + sdist | `make build` |

Run **`make install-hooks`** once per clone (`.githooks` runs `make all`). Bypass only in emergencies (`SKIP_PRECOMMIT=1` / `--no-verify`) — never to land a red suite.

## Progressive Context (Read Before Editing)

| Area / Task | Read first |
|-------------|------------|
| Source code (`src/octop_harness/`) | [src/AGENTS.md](src/AGENTS.md) |
| Tests (`tests/`) | [tests/AGENTS.md](tests/AGENTS.md) |
| Package layout, L0–L3 layers, naming, lazy imports | [docs/dev/architecture.md](docs/dev/architecture.md) |
| `root_dir` vs `workspace_dir`, `virtual_mode`, bwrap jail, `resolve_path` | [docs/dev/workspace-and-backends.md](docs/dev/workspace-and-backends.md) |
| Common pitfalls (frozen config, `ProviderConfig.id`, mypy, manager) & test rules | [docs/dev/pitfalls-and-testing.md](docs/dev/pitfalls-and-testing.md) |
| Branching, PRs, release tags, CHANGELOG, new public API checklist | [docs/dev/branching-and-release.md](docs/dev/branching-and-release.md) |
| External docs | [Deep Agents](https://docs.langchain.com/oss/python/deepagents/), [LangGraph middleware](https://docs.langchain.com/oss/python/langchain/middleware) |

## Workflow & Communication

- **Think before writing:** Read the target file's docstring and neighboring code first; state assumptions, ask when unsure, keep diffs minimal and surgical, and remove orphan symbols you introduced.
- **Verifiable outcomes:** Bug fix → failing test first; new public API → `__all__` + docstring + tests + README; behavior change → update tests + docstrings; ship bar is `make all` green.
- **Git:** Feature PRs target `develop` — never merge `develop` directly into `main` (see [branching-and-release.md](docs/dev/branching-and-release.md)). Do not `git commit` or `git push` unless explicitly asked.
- **Communication:** Default to **Chinese**; lead with the conclusion and cite code as `` `path:line` ``. Include verification commands and results before saying "done"; never call work finished if `make all` is not green.
