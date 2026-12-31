# Agent Workspace & `BackendWorkspace`

Path semantics, `virtual_mode`, shell jail behavior, and artifact failback rules for `octop-harness`.

## `root_dir` vs `workspace_dir`

Different axes — do not conflate them:

| | `root_dir` | `workspace_dir` |
|---|---|---|
| **What it is** | Mount argument when building a local backend (`filesystem` / `local_shell`) | The agent's **recommended working directory** (host absolute path, or an agent-facing rootfs path) |
| **Who uses it** | Only `resolve_backend` / deepagents backend construction | `HarnessAgentConfig`, harness assembly, `BackendWorkspace` |
| **Visible to agent / LLM?** | **No** — not a tool-API concept | Workspace semantics; relative paths are relative to it |
| **Typical role** | Where virtual `/` maps on disk | Default base for SOUL/skills/seed files and some runtime persistence |

**Do not** treat them as "two peer trees" or as "the agent choosing between root and workspace". The agent only sees path conventions; `root_dir` is a backend-assembly detail.

Factory behavior:

- If the spec does **not** pin `root_dir`, fill it from `workspace_dir` → virtual `/` aligns with the workspace (common, recommended).
- The default spec pins `root_dir="/"` + `virtual_mode=True` → the backend sees the whole machine; `workspace_dir` remains the recommended workspace (and at host-root the factory wraps a composite so deepagents offload lands in the workspace).
- `workspace_dir` may be a host absolute path or an agent-facing rootfs path (e.g. `/.octop/workspaces/<id>`). The latter is mapped by harness onto `{root_dir}/…` before local persistence, and is valid on Windows too (no drive letter). With aligned config, workspace content corresponds to virtual-FS paths from `/` (e.g. `/SOUL.md` → `{workspace_dir}/SOUL.md`).

## `virtual_mode=True` (default) and Non-Host `root_dir`

deepagents filesystem tools map `/foo` to `{root_dir}/foo` (implementation detail; the agent entry is still a rootfs path, and harness does **not** concatenate `root_dir` at the tool entry).

### `BubbledLocalShellBackend` (Linux + bwrap + non-host `root_dir` + `virtual_mode` only)

- The factory picks this only when those conditions hold; otherwise `HarnessLocalShellBackend` (dotenv refresh, conservative trusted-virtual-path mapping).
- Directory jail applies only to `execute`: bind `root_dir` to `/` inside the jail.
- In-workspace path limits are owned by deepagents / the jail; command strings stay agent-facing and are not rewritten.
- Jail cwd aligns to the virtual `workspace_dir` (falls back to `/` if the workspace is not under `root_dir`).

### No Jail (macOS / no bwrap / host root)

- `execute` runs with the host workspace as cwd.
- When not host-root and `virtual_mode=True`, trusted virtual absolute paths in command tokens and env map to `{root_dir}/…`: existing host paths win; otherwise only workspace-internal paths or paths with an existing virtual-tree ancestor. URLs, real `/usr` / `/tmp`, and host absolute paths stay unchanged.
- `root_dir` prefixes in execute output are restored to agent-facing `/…`.
- Reading artifacts uses **multi-layer failback** on the `BackendWorkspace` read side:
  - **Absolute paths:** try the `{root_dir}` mapping (`backend._resolve_path`) first; if missing, the original host path.
  - **Relative paths:** try `{root_dir}/{rel}`, then `{workspace_dir}/{rel}`.
- Bound `materialize_local` / `exists` / `aexists` / `read_text` / `aread_text` / `download_bytes` / `send_file` all use this failback.

```text
model: write_file("/gen/run.py") + execute("python /gen/run.py")
        │                              │
        ▼                              ▼
  deepagents → {root}/gen/run.py    bwrap: /gen/... inside the jail
                                    no jail: trusted virtual paths map to {root}/gen/...
model/harness then read artifacts:
  BackendWorkspace.materialize_local("/gen/out.pptx")
    → {root}/gen/out.pptx first, then original /gen/out.pptx
      (and relative paths: root → workspace)
```

## `BackendWorkspace.resolve_path` Cheat Sheet

| Input | Result |
|-------|--------|
| Does not start with `/` | `{workspace_dir}/{fragment}` |
| Starts with `/` | Under `virtual_mode`, mapped via `backend._resolve_path` onto `root_dir`; otherwise left as-is |
| `~/…` | Host path after `expanduser()` |

Relative paths that escape `workspace_dir` (e.g. `../x`) → `PermissionError`.
`skill_paths()` / `memory_paths()` go through `_backend_storage_key` (agent-facing virtual key under `virtual_mode`, **not** concatenated with `root_dir`) for deepagents Skills/Memory middleware `backend.ls` and system-prompt injection; host I/O / materialize still uses `resolve_path`.

```python
ws = agent.workspace
ws.write_text("AGENTS.md", text, force=True)
agent.init_workspace()
```
