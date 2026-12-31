# Common Pitfalls & Test Conventions

## Common Pitfalls

- **`HarnessAgentConfig` is a frozen dataclass:** adding a field means updating `to_dict` / `from_dict` as well (including `_unserializable_fields` and `_xxx_to_jsonable` helpers). `providers` is now `list[ProviderConfig]`, serialized as a JSON array not an object; `ProviderConfig` has an `id` field that must be passed at construction.
- **`ProviderConfig` requires `id`:** `id` is the first positional argument (required, no default). Hand-written `ProviderConfig(base_url=..., api_key=...)` must add `id=`; JSON deserialization goes through `from_dict` (old dict format is backward-compatible).
- **mypy strict does not allow implicit `Any` returns:** third-party SDK calls that return `Any` need an explicit `cast` or `assert isinstance(...)`, or you get `no-any-return`.
- **mypy for optional packages such as `mss`:** add `ignore_missing_imports = true` under `[[tool.mypy.overrides]]`. Do **not** use `# type: ignore[import-not-found]` (it becomes `unused-ignore` once the extra is installed).
- **deepagents skills / memory paths:** `skill_paths()` / `memory_paths()` go to deepagents via `_backend_storage_key` (`virtual_mode` → virtual `/…` key; do not concatenate host `root_dir`). `resolve_path` is only for host I/O / materialize (see [workspace-and-backends.md](workspace-and-backends.md)).
- **L1 agent storage:** agent-visible / agent-used workspace content goes through `agent.workspace` (`BackendWorkspace`); memory DB, logs, JSONL transcripts, and checkpoint SQLite are local runtime persistence and use local FS / DB drivers directly. Do not treat `root_dir` as a second workspace.
- **shell / virtual_mode:** non-host-root + `virtual_mode` + Linux + bwrap → factory picks `BubbledLocalShellBackend` to jail `execute`; otherwise `HarnessLocalShellBackend` conservatively maps trusted virtual command/env paths and uses the workspace as cwd. Reads still have `BackendWorkspace` root→original / root→workspace failback (see [workspace-and-backends.md](workspace-and-backends.md)).
- **Do not import `mss` at module top level:** import inside the function, or `import octop_harness.builtin.tools` breaks for `pip install octop-harness` without `[desktop]`.
- **`init.py` must not `from octop_harness import __version__`:** that causes a circular import. Use `from octop_harness._version import __version__` (the single source of the version is `[project].version` in `pyproject.toml`).
- **`HarnessAgentManager` is the recommended entry:** `manager.create_agent(config)` eagerly builds and caches `HarnessAgent`; `manager.stream(agent_id, request)` reuses the cached instance. Direct `HarnessAgent(config)` is still supported for backend-only work (`agent.backend`, `agent.init_workspace()`), but **all LLM chat goes through the manager**.
- **`HarnessAgentManager` is a single-process in-memory registry:** do not share one instance across processes; cross-process coordination is left to the MQ extension point (the interface is already reserved).
- **CLI uses `CliAgentManager`, not the library `HarnessAgentManager` directly:** `cli/agents/manager.py` `CliAgentManager` owns file persistence and reaches the underlying manager via `.runtime`.
- **Provider presets live in JSON, not Python:** `providers/provider_template.json` is the single source of truth; `cli/providers/registry.py` `_build_registry()` reads that JSON. Do not hard-code new providers in Python.

## Test Conventions

- **Test files mirror `src/` modules:** `src/octop_harness/init.py` ↔ `tests/test_init.py`; subpackages have matching directories (`tests/cli/`, `tests/test_config/`, `tests/test_protocols/`, `tests/slash/`, `tests/test_observability/`).
- **Mock third-party SDKs; no network:** all web-search / S3 / COS tests use mock clients; only `examples/` may use a real network.
- **Assert behavior, not implementation:** `test_idempotent_second_call_skips` checks the `templates_skipped` list, not internal branches in `_sync.py`.
- **Regex matches use raw strings:** `pytest.raises(RuntimeError, match=r"env var.*missing")`, otherwise `RUF043`.
- **Cross-platform:** CI runs on Linux, but code must land on Windows / macOS. Guard POSIX-only behavior (bwrap, `chmod`, `/proc`) with `pytest.mark.skipif`; prefer `tmp_path` / `pathlib.Path` equality over hardcoded `/`-prefix strings. See `tests/test_bwrap_shell*.py` and `tests/test_docker_sandbox.py`.
- **Before a PR:** full suite green, mypy 0 issues, ruff clean — CI runs the same.
