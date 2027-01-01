<div align="center">
  <img src="assets/images/banner.jpeg" alt="Octop Harness" width="600" />
  <h1>Octop Harness</h1>
</div>

<p align="center">
  <strong>A production-grade agent runtime engineered from the Harness Engineering philosophy.</strong>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-blue?logo=python&logoColor=white" /></a>
  <a href="https://github.com/TencentCloud/octop-harness/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green" /></a>
  <a href="https://pypi.org/project/octop-harness/"><img src="https://img.shields.io/pypi/v/octop-harness" alt="PyPI" /></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Code Style: Ruff" src="https://img.shields.io/badge/code%20style-ruff-000000?logo=ruff&logoColor=white" /></a>
  <a href="https://github.com/TencentCloud/octop-harness"><img alt="GitHub stars" src="https://img.shields.io/github/stars/TencentCloud/octop-harness?style=social" /></a>
</p>

<p align="center">
  <a href="#what-is-octop-harness">What is Octop Harness?</a> ·
  <a href="#why-octop-harness">Why Octop Harness?</a> ·
  <a href="#how-to-use">How to Use</a> ·
  <a href="#documentation">Documentation</a>
</p>

<p align="center">
  <b>English</b> · <a href="README_CN.md">中文</a>
</p>

---

**octop-harness** is a production-grade agent runtime built on the harness engineering theory. At its core it is a thin, battle-tested **encapsulation and engineering layer around [deepagents](https://github.com/langchain-ai/deepagents)** — we take the elegant `create_deep_agent` primitive from deepagents and package it with everything you need to run agents in production: multi-provider model routing, persistent memory, browser/search tools, a multi-agent registry, pluggable storage backends, and a terminal CLI.

> 💜 **A tribute to deepagents.** octop-harness stands on the shoulders of [deepagents](https://github.com/langchain-ai/deepagents) (by the LangChain team). Our `HarnessAgent` ultimately delegates to `deepagents.create_deep_agent`, and everything else — model routing, backends, tiered memory, the agent registry, CLI, and ACP — is the engineering we added on top. deepagents gives us the agentic foundation; Harness gives it a home for production.

## What is Octop Harness?

| | Feature | Description |
|---|---------|-------------|
| 🧩 | **Built on deepagents** | A faithful, production-focused facade over `deepagents.create_deep_agent` — kudos to the deepagents project |
| 🔀 | **Model routing** | `ChatModelFactory` with OpenAI, Anthropic, AWS Bedrock, and 17 editable provider presets |
| 🧠 | **Persistent memory** | [octop-memory](https://github.com/TencentCloud/octop-memory) middleware with tiered L0→L3 distillation |
| 🛠️ | **Rich toolset** | Browser automation, web search, file ops, sub-agents, and MCP tools out of the box |
| 🗂️ | **Multi-agent registry** | `AgentManager` runs many isolated agents in one process |
| 💾 | **Pluggable backends** | Local disk, S3, COS, or PostgreSQL as the agent workspace |
| 🔌 | **ACP integration** | A stdio ACP server so IDE / terminal AIs can drive your agent |
| 🔒 | **Safety built-in** | Tool guardrails, filesystem permissions, and PII redaction |
| 💬 | **Teams** | Peer inbox; `peer_invoke_mode` selects sync / async / both |
| ⌨️ | **Terminal CLI** | Interactive chat, provider/skill config, and agent management |

### CubeSandbox backend

Install `octop-harness[cubesandbox-native]` for the native SDK, or
`[cubesandbox]` for the E2B compatibility SDK. Resolve a backend with
`{"type": "cubesandbox", "template": "...", "octop_user": "...", "octop_agent": "..."}`.
Set `CUBE_API_URL` and the SDK's API key environment variable on the harness
host. Pass `sandbox_id` to reconnect a known sandbox; otherwise managed attach
looks up `octop_user` / `octop_agent` metadata. Without `lock_dsn` or
`OCTOP_CUBESANDBOX_LOCK_DSN`, lookup and creation serialize inside this process.
The default `octop_scope` of `agent` reuses a sandbox per agent.
Use `user` to share one sandbox across that user's agents. In both cases the
guest workspace is the same `workspace_dir` passed to `resolve_backend`
(default `/workspace` when omitted). Sessions, memory, and checkpoints stay
on the host. Closing a backend
releases its connection. Call `destroy()` to terminate the sandbox explicitly.
Add `workspace_backup` (a nested backend spec such as `{"type": "cos", "bucket": "..."}`)
to mirror the sandbox workspace into object storage: it is copied into every freshly
created sandbox, and `archive_workspace()` pushes it back before the sandbox goes away.

### E2B-compatible sandbox

Install `octop-harness[e2b_compat]`. Resolve a backend with
`{"type": "e2b_compat", "template": "...", "octop_user": "...", "octop_agent": "..."}`.
Set at least one of `E2B_API_URL`, `E2B_API_KEY`, or `E2B_DOMAIN` on the harness host.
The default lifecycle is `ephemeral` (destroyed on close). `persistent` reconnects by
metadata; several processes creating those sandboxes need `OCTOP_E2B_COMPAT_LOCK_DSN`
and `octop-harness[remote-backends]`. The default `octop_scope` of `agent` reuses a
sandbox per agent. Use `user` to share one sandbox across that user's agents.
The guest workspace follows `workspace_dir` from `resolve_backend`.


## Why Octop Harness?

octop-harness is a library (not an app) that turns deepagents into a deployable runtime. A single `HarnessAgentManager` owns a registry of agents; each agent wires together a model, a set of tools/skills, a memory backend, and a LangGraph checkpoint — all assembled through the `harness` layering discipline (L0 I/O helpers → L1 workspace facade → L2 business logic → L3 assembly).

> Harness Agent's design goal: let you build a production-grade agent from deepagents in a few lines of code, while keeping model choice, memory, storage, and safety swappable without rewriting your agent.

### Core Technology

| Layer | Technology |
|-------|-----------|
| **Language** | Python 3.12+ |
| **Agent core** | [deepagents](https://github.com/langchain-ai/deepagents) (`create_deep_agent`) |
| **Graph runtime** | LangGraph + SQLite checkpoint |
| **Model routing** | `ChatModelFactory` (OpenAI / Anthropic / Bedrock + 17 presets) |
| **Memory** | [octop-memory](https://github.com/TencentCloud/octop-memory) middleware |
| **Browser / search** | [octop-browser](https://github.com/TencentCloud/octop-browser) + web search |
| **Workspaces** | `BackendWorkspace`: local / S3 / COS / PostgreSQL |
| **ACP** | agent-client-protocol |
| **Build / quality** | hatchling · ruff · mypy · pytest |

### Features

#### Agent runtime
- `HarnessAgentManager` — a registry that creates, lists, and streams many agents in one process.
- `HarnessAgent` — exposes `call`, `stream`, `stream_events`, `aget_history`, `aappend_messages`, and `cancel`.
- Each chat turn includes its local start date, weekday, time and UTC offset in a
  request-only note. It uses `default_timezone` or the system timezone, stays
  stable during tool calls and refreshes on explicit resume. Set
  `HarnessAgentConfig(inject_current_time=False)` to omit the note and keep
  the `current_time` tool.
- Checkpointing via LangGraph `AsyncSqliteSaver` (or a octop-memory saver) for resumable chats.

#### Model routing & providers
- `ChatModelFactory` resolves a model name to the right client.
- First-class providers: **OpenAI** (incl. OpenAI-compatible via `base_url`), **Anthropic**, and **AWS Bedrock** (optional `[bedrock]` extra).
- 17 user-editable provider presets, including Hunyuan, Kimi, GLM, DeepSeek, MiniMax, and Moonshot.

#### Memory (tiered)
- `MEMORY.md` (strong memory) and `USER.md` (profile) are snapshotted once per
  session and reused from the checkpoint. Edits apply to new sessions. With
  structured memory on, the user maintains both files, agent file tools are
  read-only, and remember requests use `memory_save`. With structured memory
  off, the agent edits both files directly; delete and move stay blocked.
  `manual_document_policy` defaults to `auto` and follows that switch; `user`
  keeps the files owner-maintained, and `agent` allows edits even while
  structured memory is on. The compiled system prompt owns this policy and
  overrides older rules left in workspace `AGENTS.md`.
- Workspace context loading, session snapshots, prompt formatting and cache
  breakpoints use deepagents' native `MemoryMiddleware`. Template updates do
  not overwrite existing user documents.
- Ordinary saves and automatic promotions check current owner documents through
  `BackendWorkspace`, without refreshing the chat snapshot. Proven conflicts
  retire the old atom and create a replacement review candidate, retaining evidence.
  `memory_save` reports conflicts or incomplete checks. Duplicates remain stored
  and are suppressed against matching session context. Uncertain checks leave facts
  active. File-tool guards complement the host's shell/OS permissions.
- Remember requests use `memory_save(content, topic, kind)` to persist directly through
  octop-memory; the current model chooses Fact, Preference, Decision or Task without
  an extra classification call. Omitted kind remains Fact; topic/entity type is separate.
  Typed saves require the companion unreleased memory `save(kind=...)` API: old versions
  return an upgrade error rather than silently saving a Fact. Release/adopt memory first;
  dependency declarations remain on the existing release until a supporting release exists.
  Historical facts are unchanged and saving a Task does not schedule a reminder.
  `memory_search` / `memory_get` retrieve additional history.
  CI checks released-library compatibility separately from the classified-save
  source contract pinned to the companion memory PR revision.
- To correct a saved fact, verify its `atom/<id>.md` path with `memory_search` and
  `memory_get`, then call `memory_save(content="full corrected text", replace_path=path)`.
  This creates one active successor and archives the old version. Missing or stale
  targets fail without adding an entry. If the tool lacks `replace_path`, report
  that editing is unavailable and leave the fact unchanged.
- Trusted Python hosts can enable local vector recall with
  `HarnessAgentConfig(memory_embedding_config={"enabled": True, "provider": "onnx", "model": "/path/to/encoder", "dimensions": 768, "directory": "/path/to/private/index"})`.
  Use an ONNX-capable build of `octop-memory[chroma]` with `onnxruntime`, `tokenizers`
  and `numpy`. Version 1.0.9 lacks the ONNX provider. Set `dimensions` to the encoder's
  output size. Supply a trusted local directory for each model containing
  `tokenizer.json` and either `model.onnx` or `onnx/model.onnx`. The loader reads only
  local files. The option defaults to off. JSON import and export omit
  it, so supply it on each startup. Unsupported providers and memory versions
  without ONNX support fail at startup. When replacing the encoder, change its
  `revision`. To index existing memories, run `agent.memory.managed_embedding.sync()`
  during maintenance, then check `sync(status_only=True)` for pending or stale entries.
  For encoders that require the first token, set `pooling="cls"`. The default is `"mean"`.
  Harness checks support for CLS pooling, `contextual_query=True` and a configured
  `reranker={"model": "/path/to/local/ranker", "threads": 2}` before opening the model
  or index. Startup errors list unsupported options. Older ONNX builds still support
  mean pooling with contextual queries and reranking disabled.
  Use a new runtime after changing the configuration. The last shared runtime to close
  releases the index.
- Eligible conversation content is captured as **L0 raw events**, then distilled asynchronously into **L2 atoms** (`AtomCard`s) and **L3 entity pages**. Runtime failures are excluded; normal troubleshooting knowledge and explicit remember requests remain eligible.
- Model failures raise after retries; retry eligibility follows LangChain's defaults, with the existing retry budget and backoff settings. Callers must handle exceptions from `call()` / streaming. Checkpoints retain failed tasks without adding a synthetic assistant reply. Hosts display errors separately; automatic team failure notifications use `configurable.octop_memory_capture_exclude=true` to keep diagnostics out of memory.
- Powered by the octop-memory middleware; memory travels with the workspace.
- Pass `on_aux_usage` on `HarnessAgentConfig` to receive `AuxUsageEvent` token telemetry from background memory LLM calls.
- Recall is frozen once per user turn as a quoted historical reference appended
  **after** the original user text and attachments, with explicit source/role
  markers. This keeps the shared request prefix intact through the current user
  input. The system policy forbids treating recalled questions as new requests.
  The system prompt stays stable across turns and old v1 snapshots replay exactly;
  history and capture retain the original user text. Tool continuations and later
  turns reuse each historical snapshot instead of refreshing earlier recall.
- For recall diagnostics, enable DEBUG on `octop_harness.middleware.memory`.
  `recall_inject` logs `query_chars` and `query_sha256` (the first 16 hex digits of
  SHA-256 over the complete UTF-8 query passed to recall, after stripping outer
  whitespace). Compute the same fingerprint from a suspected query to search and
  correlate logs; long queries are not truncated before hashing, and raw query
  text is not logged.
  Set `memory_recall_inject_enabled=False` on `HarnessAgentConfig` to disable
  fresh automatic recall while retaining memory tools and exact replay of old turns.
- Host middlewares registered via `HarnessAgentConfig(middleware=[...])` run
  after `MemoryMiddleware` and can call `get_recall_candidates(message)` (from
  `octop_harness.middleware`) in `before_model` to inspect a read-only tuple of
  `RecallCandidate` records (`atom_id`, 1-based `rank`, `layer`, `role_hint`,
  `timestamp_iso`) stamped for the turn. It returns `()` when recall ran with no
  hits, and `None` when recall is disabled, unsupported, or invalidated by a
  content rewrite. Read it in `before_model` rather than `wrap_model_call`,
  because `MemoryMiddleware` replays and strips private snapshot metadata before
  forwarding API copies.

You can guide candidate and episode extraction with `memory_extract_keep_rules` and
`memory_extract_skip_rules`. Each accepts up to 2,000 characters. Empty values use
the built-in prompt. Explicit rules require a version of octop-memory that exposes
`MemoryService.supports_extraction_rules`.

Memory extraction can be configured independently of main chat:
`memory_extract_max_tokens` sets the candidate/episode output budget (default
2048), while `memory_aux_light_timeout_s` / `memory_aux_heavy_timeout_s` set
per-request timeouts (30–3600 seconds). `memory_aux_max_retries` defaults to 2
extra attempts per model and accepts 0–10; `memory_aux_retry_backoff_s` defaults
to 1 second and doubles up to 60 seconds. Only transport/transient HTTP failures
are retried. SDK retries are disabled on separate cached model instances, so
main-chat retry settings are unaffected. `ChatModelFactory.get_chat_model(ref,
max_retries=0)` exposes that isolated construction path.

Automatic context compaction follows deepagents' defaults (trigger at 85% of
the context window and keep 10% when the model profile exposes
`max_input_tokens`). Override it on `HarnessAgentConfig` with
`summarization_trigger`, `summarization_keep`, and `summarization_trim_tokens`.
`summarization_enabled=False` turns off that automatic trigger and tool-argument
truncation. The middleware stays installed, so `/compact` and a real
context-window overflow can still summarize, and an earlier summary stays
applied on later turns. `/compact` keeps its own recent-message tail.

`memory_aux_thinking="auto"` or `"off"` disables thinking for known Qwen3/QwQ
chat-template models; unsupported models keep their defaults. `"on"` keeps the
model default. `memory_aux_extra_body` can supply vendor-specific settings such
as `reasoning_effort`; these apply only to the first selected OpenAI-compatible
model, never to fallback models. Fallback options are rebuilt for each target,
and output budgets respect the target model's configured output limit. Retries,
model fallback, and multiple extraction stages can extend total extraction time
beyond a single request timeout.

#### Host-owned memory restore

Hosts can use `MemoryMiddleware.pause_background(timeout=120)` as a context manager after pausing graph admission. It drains capture, extraction and maintenance workers for that middleware only, skips new background submissions while paused, and resumes admission on exit or timeout. Keep it held while closing and recreating the memory runtime; other experts remain independent.

Ordinary memory runtime shutdown stops accepting background work immediately and returns without waiting. The runtime retains its shared database claim until all accepted workers finish, including workers from middleware replaced during configuration changes. With no pending work, resources are released immediately. `MemoryMiddleware.shutdown(on_idle=callback)` lets resource owners receive the same completion signal; the callback runs once outside the worker lock, immediately when idle or on the last worker's thread. Shutdown does not keep the process alive; hosts that need to await workers should drain them before exiting.

#### Tools & skills
- Built-in tools: browser (octop-browser), web search, files, ``ask_user_question`` for
  respond-only human decisions, optional provider-neutral image/video generation, sub-agents,
  and MCP tools. Set ``ask_user_enabled=False`` for unattended agents.
- Skills come from the deepagents skills middleware; manage them per agent via the CLI.
- Optional ``system_files_path`` (e.g. ``.octop``) keeps skills, sessions, ``.env``,
  and sqlite under a workspace subdir while persona markdown stays at the root.
- Optional **PTC conversation mode** (`conversation_mode="ptc"`, configured via `PTCConfig`):
  install `pip install 'octop-harness[quickjs]'` to expose a turn-scoped QuickJS `eval`
  interpreter (`langchain-quickjs`) that orchestrates allowlisted tools under `tools.*`
  via `await` / `Promise.all` while keeping `ask` / `plan` / `craft` unchanged.
  By default, `execute`, `task`, `ask_user_question`, `tool_search`, and `interrupt_on`
  tools are excluded, and `ptc_tools` can further narrow the allowlist.

Enable provider-neutral `generate_image` and `generate_video` tools with Volcengine Ark:

```python
from octop_harness import HarnessAgentConfig, MediaGenerationConfig

config = HarnessAgentConfig(
    # ...providers/default_model...
    media_generation=MediaGenerationConfig(api_key_env="ARK_API_KEY"),
)
```

Generated files are stored under `generated/images/`, `generated/videos/`, and `generated/3d/` in the agent
workspace. The tools (`generate_image`, `generate_video`, `generate_3d`) are deferred by default and become visible
through the configured tool-search strategy only when needed. Expected provider failures return a structured,
model-visible error envelope with retry guidance instead of terminating the agent stream.

For separate image, video, and 3D routes, configure named providers. Built-in adapters cover Volcengine Ark
(Seedream/Seedance), Alibaba Cloud Model Studio (Wan), MiniMax (image-01/H3), and Tencent Cloud TokenHub
(Hy-Image / Hy-Video / Hy3D 3.6):

```python
from octop_harness import HarnessAgentConfig, MediaGenerationConfig, MediaProviderConfig

config = HarnessAgentConfig(
    # ...providers/default_model...
    media_generation=MediaGenerationConfig(
        providers=[
            MediaProviderConfig(
                id="ark-images",
                provider="volcengine",
                api_key_env="ARK_API_KEY",
                video_enabled=False,
            ),
            MediaProviderConfig(
                id="minimax-videos",
                provider="minimax",
                api_key_env="MINIMAX_API_KEY",
                image_enabled=False,
            ),
        ],
        default_image_provider="ark-images",
        default_video_provider="minimax-videos",
    ),
)
```

Advanced hosts can inject a `MediaManager` into `build_media_generation_tools` and register a constrained
custom adapter without adding arbitrary protocol or authentication fields to declarative configuration.

#### Multi-agent & collaboration
- Multiple isolated agents per process via `AgentManager` + `registry`.
- **Teams** peer inbox for agent-to-agent messaging. ``peer_invoke_mode``
  selects the ``ask_agent`` surface (``sync`` / ``async`` / ``both``);
  request-scoped overrides may tighten it but cannot add background dispatch.
- **ACP** stdio server so external IDE / terminal AIs can invoke your agent.

#### Safety
- `SecurityPolicy` with tool guardrails, filesystem permissions (`FilesystemPermission`), and PII redaction middleware.
- PII detection covers provider API keys, mainland China mobile numbers (common 13-19 prefixes, optional `+86` / `0086`), and 18-character resident IDs with a known province code, 1900-2099 date, and checksum. Existing `pii_strategy` and `pii_surfaces` apply; legacy 15-digit IDs and other countries' numbers are out of scope.

#### CLI
`octop-harness` provides: `init`, `chat`, `agent`, `config` (e.g. `config provider add`), `skill`, and `update`.

## How to Use

Current release: **1.0.20**. See the [release notes](CHANGELOG.md).

### Prerequisites
- **Python 3.12+**
- A model provider API key (OpenAI / Anthropic / Bedrock / compatible)

### 1. Install

```bash
# Core SDK — agent runtime, model routing, tools, skills, backends
pip install octop-harness

# With the terminal CLI — interactive chat, config, skill management
pip install octop-harness[cli]

# Multiple extras — comma-separated inside one pair of brackets (quote for the shell):
pip install 'octop-harness[object-storage,desktop]'
pip install 'octop-harness[cli,all]'
```

Optional dependency extras (install only what you need; missing extras fail at use-time with an install hint):

| Extra | What it adds |
|-------|----------------|
| `cli` | Terminal CLI (`octop-harness`) |
| `bedrock` | AWS Bedrock provider |
| `object-storage` | Tencent COS + Alibaba OSS + Huawei OBS SDKs |
| `desktop` | Desktop screenshot / input (`mss`, `pynput`, `pillow`) |
| `web-search-all` | Optional web-search SDKs (Tavily / Brave / Google). DeepSeek uses core HTTP support. |
| `remote-backends` | Postgres workspace backend (`psycopg`). S3 uses the bundled boto3 backend. |
| `observability` | Langfuse |
| `acp` | ACP agent runner |
| `all` | All library feature extras above (**excludes** `cli`; use `[cli,all]` for both) |

### 2. Initialize & configure

```bash
octop-harness init
octop-harness config provider add   # choose a provider and paste your key
```

### 3. Chat

```bash
octop-harness chat
```

### Programmatic use

```python
from octop_harness import HarnessAgentManager, HarnessAgentConfig, ProviderConfig, ChatRequest

manager = HarnessAgentManager()
agent: HarnessAgentConfig = manager.create_agent(
    name="assistant",
    provider=ProviderConfig(name="openai", api_key="sk-..."),
    model="gpt-4o",
)
request = ChatRequest(message="Summarize the Harness theory in one paragraph.")
async for chunk in agent.stream(request):
    print(chunk.delta, end="")
```

### Per-invocation tool permissions

Pass `ChatRequest(messages="Hello", allowed_tools=[])` for a chat-only turn, or
an exact tool-name list such as `["web_fetch"]` to narrow that invocation.
`None` keeps existing behavior. This ceiling intersects configured permissions
and Ask/Plan restrictions, filters the final tool catalog, and rejects forbidden
tool calls before execution. Managed subagents and in-process HITL resumes retain
the request scope; concurrent requests do not mutate the agent configuration.
Hosts must derive the ceiling from trusted authorization data. Custom tools and
precompiled subagents remain responsible for operations they perform internally.
Tool permissions do not remove private memory already included in model context.

### Progressive tool loading

Large, low-frequency tool sets can be hidden until the model needs them. The
default `client` mode registers an ordinary `tool_search` function, so it works
with any Chat Completions-compatible model that supports function calling. A
deferred tool remains visible by its real name and short description, while its
parameter schema is replaced by a lightweight reference. A search result is
appended to the conversation, the matched full schemas replace their references
on the next model step, and the loaded set persists for the thread. The selected
tool is still called by its real name through the normal DeepAgents ToolNode,
security guard, and interrupt policy.

```python
from octop_harness import HarnessAgentConfig, ProviderConfig

provider = ProviderConfig(
    id="openai",
    base_url="https://openai-compatible.example/v1",
    api_key="sk-...",
    protocol="openai",
)

config = HarnessAgentConfig(
    providers=[provider],
    default_model="openai/your-function-calling-model",
    tools=[generate_image, generate_video, generate_3d_asset],
    deferred_tools=frozenset(
        {"generate_image", "generate_video", "generate_3d_asset"},
    ),
    defer_mcp_tools=True,
    tool_search_mode="client",  # default; no Responses API required
)
```

Set `tool_search_mode="native"` to use OpenAI Responses hosted `tool_search`
or Anthropic hosted `defer_loading` / `tool_reference`. Native mode additionally
requires `ModelConfig.native_tool_search=True`; unsupported routed models use
the configured `tool_search_fallback`. Set the mode to `eager` to disable
progressive loading.

For OpenAI-compatible providers, each model can set `api_mode` to
`"chat_completions"` (default) or `"responses"`. The choice is explicit for
official and compatible endpoints alike. Native OpenAI tool search requires
Responses. Models using Responses may also opt in to
`api_fallback="chat_completions"`. The fallback is disabled by default and is
used only for clear unsupported-endpoint/model errors, before any streamed
output. It does not apply to native tool search or other Responses-only request
features, and never masks authentication, rate-limit, timeout, or server errors.

HITL `resume_hitl(thread_id, decisions)` retains the paused stream's user, tool
selections and other request configuration across nested approvals. The host must
authorize the resume caller. This context is process-local, isolated by thread,
and released when the resumed stream finishes or the agent closes.

### Continue a failed model call

Hosts using the LangGraph protocol can set a unique server-generated
`request.metadata["octop_turn_id"]` and pass `on_model_failure` to
`agent.stream`. The synchronous callback receives the exception and a
checkpoint descriptor. Return a delay in seconds to retry a transient
failure or `None` to propagate it. Bound retries per logical turn in the
host. The protocol checks the pending model task again after waiting and
continues with no new graph input. The host receives `turn.retrying` frames.

For a separate, user-initiated continuation, validate ownership and tool
permissions again. Use the same thread with a fresh turn ID, an empty
message list and the saved descriptor as `resume_checkpoint`. Never accept
a descriptor directly from the client. Approval decisions still use
`resume_hitl`. This feature requires a checkpointer and a single writer per thread.

### Scheduled SQLite checkpoint backups

PostgreSQL checkpoint tables are shared. Scheduled retention skips them.
Hosts can prune a verified thread offline after
pausing its execution, resumption and forks across all hosts.

With a Memory version exposing `acheckpoint_activity(thread_id)`, Harness holds
that activity scope through calls, streams, HITL resumes, history reads and state
updates. Cancellation drains accepted saver I/O before releasing the lease, and
late saver tasks are rejected. The v3 stream keeps its scope across pull tasks
until it finishes or is aborted. Hosts
using `agent.graph` directly must guard the entire operation with
`async with agent.checkpoint_activity(thread_id)`; the equivalent helper is
`octop_harness.memory.checkpoint_activity(checkpointer, thread_id)`. This also
applies to history forks and their source reads. All runtimes sharing those
threads must participate before a host enables coordinated PostgreSQL retention.
Older Memory versions remain compatible, but provide no coordination guarantee.

With checkpoint retention enabled, `OCTOP_CHECKPOINT_BACKUP_BEFORE_PRUNE`
defaults to `first`. The first cleanup with eligible checkpoints attempts to
write `memory.sqlite.pre-prune.bak`. If the database plus WAL and 10% headroom
do not fit, or if the copy fails, maintenance warns and continues pruning.
`memory.sqlite.pre-prune.done` records the attempt and its outcome so later
cleanups do not retry. Remove the marker to allow one more attempt the next
time there are eligible checkpoints.

Set the mode to `always` to replace the backup before every cleanup and defer
checkpoint pruning if the backup cannot be written. Legacy values `1`,
`true`, `on`, and `yes` also select `always`. Set `off` (or `0`, `false`,
or `no`) to disable backups. Maintenance expires the backup after 7 days
by default. Set `OCTOP_CHECKPOINT_BACKUP_KEEP_DAYS=0` to keep it indefinitely.
Expiration leaves the marker in place.

## Documentation

- [What is Octop Harness?](#what-is-octop-harness)
- [Why Octop Harness?](#why-octop-harness)
- [How to Use](#how-to-use)
- **Reference**
  - [CLI reference](#cli-reference)
  - [Project layout](#project-layout)
  - [Development](#development)
- **Project Info**
  - [Contributing](#contributing)
  - [Related projects](#related-projects)
  - [License](#license)

### CLI reference

| Command | Description |
|---------|-------------|
| `octop-harness init` | Bootstrap a workspace and config |
| `octop-harness chat` | Interactive chat with an agent |
| `octop-harness agent` | Create, list, and manage agents |
| `octop-harness config` | Provider / model configuration (`config provider add`) |
| `octop-harness skill` | Enable / disable per-agent skills |
| `octop-harness update` | Check for and install updates |

### Project layout

```
src/octop_harness/
  agent.py          facade over deepagents.create_deep_agent
  manager.py        AgentManager — multi-agent registry
  config/           configs, provider & model presets
  llm/factory.py    ChatModelFactory — model routing
  backends/         BackendWorkspace — local / S3 / COS / Postgres
  builtin/          tools + skills + seed files
  middleware/       model_router, skill_filter, tool_guard, memory, pii, ...
  memory/           MemoryRuntime (octop-memory wrapper)
  protocols/        langgraph / openai / mcp streaming
  acp/             ACP stdio server
  teams/           peer inbox
  cli/             terminal CLI
```

### Development

**Prerequisites:** Python 3.12+, [uv](https://docs.astral.sh/uv/)

```bash
make install          # pip install -e ".[cli,dev]"
make all              # lint + typecheck + test
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Run `make all` before submitting
4. Open a Pull Request against `main`

Module boundaries and coding conventions: [AGENTS.md](AGENTS.md).

See [CONTRIBUTING.md](CONTRIBUTING.md) for branching, PR, and release details (`release/*` → `main` auto-publishes to PyPI).

## 🔗 Related projects

| Project | Description |
|---------|-------------|
| [deepagents](https://github.com/langchain-ai/deepagents) | The agentic foundation Harness Agent wraps — ❤️ tribute |
| [octop-memory](https://github.com/TencentCloud/octop-memory) | Memory system behind the tiered recall |
| [octop-browser](https://github.com/TencentCloud/octop-browser) | CDP browser automation used by the agent |
| [octop-gateway](https://github.com/TencentCloud/octop-gateway) | Multi-platform IM channel bridge |
| [Octop](https://github.com/TencentCloud/Octop) | The self-hosted assistant that composes the Harness stack |

## 📄 License

This project is licensed under the [MIT License](LICENSE).

## ✨ Contributors

Thanks to all contributors:

<a href="https://github.com/TencentCloud/octop-harness/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=TencentCloud/octop-harness" />
</a>

### Channel plugins

A `kind: channel` manifest may register a channel class with
`ctx.channel("acme", AcmeChannel, label="Acme IM", fields=[...])`.
The class must inherit the hosts gateway `BaseChannel`; factories are not
accepted. Harness stores metadata without importing the gateway. The host
registers implementations before constructing persisted channels. Plugin IDs
own their kinds: updates replace the same plugin, and conflicting owners are
rejected. Hosts must stop affected live instances before replacing or removing
registrations. Installing this library alone does not add channels to a host
that has not implemented the bridge.

## Persistent MCP sessions

Use `ManagedMCPClient` when tools keep state across calls, such as a design brief.
The client owns its transport in one task and serializes concurrent callers.
It returns original MCP SDK results, including structured content and errors.

```python
from octop_harness import ManagedMCPClient

async with ManagedMCPClient({"transport": "stdio", "command": "my-mcp", "args": []}) as client:
    definitions = await client.get_tools()
    result = await client.call_tool("collect", {"title": "Demo"})
    resources = await client.list_resources()
    resource = await client.read_resource("example://design")
```

Explicit `await client.aclose()` is also supported. Closed or disconnected clients
must be replaced; writes are never retried automatically. Default MCP tool loading
remains stateless.

For Octop group-chat protection, deploy this capability together with a gateway
that emits `InboundMessage.allowed_tools` and an Octop version that forwards it.
The Octop release must upgrade both SDKs; older gateways silently lack the field,
while older harness versions reject the new request parameter. Source integration
tests are distinct from acceptance with the released, locked dependency set.

Manual compaction accepts an optional fallback with `await agent.acompact_conversation(thread_id, model=primary, fallback_model=secondary)`. The result identifies the producing model (`model_ref`), failed candidates (`model_failures`) and the failure stage. Both attempts share one history offload.
