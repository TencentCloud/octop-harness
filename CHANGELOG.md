# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### 新增

- 新增按回合（turn）生效的 `ptc` 对话模式与声明式 `PTCConfig`：安装可选依赖 `octop-harness[quickjs]`（`langchain-quickjs`）后，仅在 `conversation_mode="ptc"` 时暴露 `eval` 并将当前回合授权的非高危工具（自动排除 `execute`、`task`、`ask_user_question`、`tool_search` 与 `interrupt_on` 审批工具，支持 `ptc_tools` 收窄白名单）映射到 QuickJS `tools.*` 异步命名空间；`ask` / `plan` / `craft` 模式不受影响。

## [1.0.20] - 2026-12-31

### 新增

- 手动压缩支持备用摘要模型，并返回实际生成摘要的模型、失败候选和失败阶段（TencentCloud/Octop#3076）。
- Python 宿主可用 `memory_embedding_config` 显式启用本地 ONNX 召回。共享实例按模型配置隔离，最后一个引用释放后由记忆库关闭索引。默认关闭，JSON 不导入也不导出该选项。

### 修复

- 本地 ONNX 启动时检查上下文查询、重排和 CLS 池化所需的记忆库能力，避免旧版静默忽略配置。启动失败的实例不会释放其他实例持有的共享记忆。
- 关闭记忆运行时后，等待已接收的后台任务结束再解除核对回调，避免循环引用使本地分词器延迟到后续请求时才回收。
- 将 `langchain-openai` 升级到 1.3.5：Responses API 未返回 `usage.total_tokens` 或返回空值时，按输入和输出计数求和，避免会话标题生成、记忆提取等调用因用量校验失败而丢失回复。
- 当回合指定 `workspace_cwd` 时，`HarnessLocalShellBackend` 改为通过子进程 `cwd` 直接在该目录执行本地 shell 命令，不再由文件系统守卫拼接 `cd -- <project> &&` 前缀；使用 `virtual_tool_root` 的 bubblewrap 沙箱仍保留原有行为。

## [1.0.19] - 2026-12-31

### 新增

- 支持按回合（turn）生效的 `workspace_cwd`：工具调用、托管 ACP 运行与 HITL 恢复均以该目录为工作起点，沙箱后端和虚拟根目录场景按各自规则映射。`HarnessAgent.resume` 新增 `configurable` 参数，可在进程重启后补充回退配置，且不覆盖 `thread_id` 与暂停时已有的取值。

### 变更

- 精简根目录 `AGENTS.md` 开发手册，并将详细说明拆分到 `docs/dev/` 下的专题文档；修正其中的测试目录名。

## [1.0.18] - 2026-12-31

### 新增

- Docker 沙箱可通过 `base_url` / `docker_host` 连接远端 API，并支持 TLS 证书目录。未指定时仍使用本机 `from_env`。默认 `allow_network=true`。
- CubeSandbox、E2B 兼容和 OpenSandbox 在 `resolve_backend(..., workspace_dir=...)` 时使用调用方传入的 `workspace_dir` 作为访客工作区；未传入时 Cube / E2B 回退 `/workspace`，OpenSandbox 保持沙箱根目录映射。sessions、memory、checkpoints 仍由宿主放在同一 `workspace_dir`。
- 新增 OpenAI 兼容的图像与视频生成服务，支持图像生成/编辑、文生视频和图生视频；可选 API key 与 HTTP base URL。OpenRouter 主机走 JSON 视频请求。
- 入站 ACP 同时提供协议 v1 和 v2。客户端在 `initialize` 里选择版本；v2 覆盖会话基线方法、提示接受与 `state_update`、`messageId`、`session/resume` 历史回放，以及 `idempotencyKey`。
- 入站 ACP v2 在每次模型调用后发送 `usage_update`（`used` 为本次提示 token 数，`size` 为专家的上下文窗口）；`session/new` 与 `session/resume` 的响应带 `availableCommands: []`。
- 入站 ACP 在握手完成后拒绝重复的 `initialize`（`-32600`），与 v2 规范一致；握手失败（如 `-32022`）后仍可用受支持的版本重试。
- 入站 ACP v2 补齐三类更新：每段文本结束时发送整条消息的 `agent_message` / `agent_thought` 更新（内容为该段全文，按 `messageId` 覆盖）；`task` 工具调用作为子会话上报 `subagent_update`（开始、参数到达后补全标题、结束）；对话压缩时发送 `compaction_update` 与 `compaction_summary_chunk`。
- 入站 ACP 可通过会话 `configOptions`（`id=expert`）列出多个专家，并用 `session/set_config_option` 切换当前会话的 harness。v2 使用 `configId`，类别仍为扩展值 `_expert`。
- 入站 ACP 的 `resolve_harness` 可以是同步或异步，宿主可以在 `initialize` 之后再启动专家。
- 入站 ACP 支持 `session/load` 回放历史、`session/resume`、`session/list` 和 `session/close`；v1 未知会话的提问返回 JSON-RPC `-32602`，v2 返回 `-32002`，取消中的回合返回 `stopReason=cancelled`。关闭后再加载会恢复该会话上次选中的专家；进行中的回合不能切换专家。
- 入站 ACP 在工具需要审批时发送 `session/request_permission`，按用户的选择继续或拒绝该工具；v2 等待期间上报 `requires_action`。
- `ChatRequest` 新增 `working_dir`：本次调用的 shell 命令和模型给出的相对路径以该目录为起点，专家自己的文件仍留在专家工作区，用绝对路径访问。目录不存在时拒绝这次调用。`HarnessAgent.working_dir_problem()` 可判断后端能否使用某个目录。入站 ACP 把会话的 `cwd` 作为工作目录，目录不存在、沙箱、远程存储或无法访问该目录的专家会以 `-32602` 拒绝建立会话。
- `run_harness_acp_server` 新增 `session_store_dir`：会话的工作目录、所选专家、标题和幂等键会落盘，进程重启后 v2 仍可 `session/list`、`session/resume` 并沿用原消息 ID，v1 `session/load` 会恢复原专家。幂等键在对应消息仍保留期间一直有效。
- 入站 ACP 在 `session/resume` 之后以及会话标题首次生成时发送 `session_info_update`。历史回放包含全部仍保留的消息。
- 入站 ACP 不声明 `systemPrompt`。客户端若仍传入该字段，`session/new` 和 `session/resume` 返回 `-32602`，并且不创建、不恢复会话。
- 带 `method` 且 `id` 为 `null` 或其他非法值的请求返回 `-32600`，响应里的 `id` 为 `null`。

### 修复

- 入站 ACP v2：被拒绝的工具调用若由流重复送达结果，结果内容只上报一次。
- 入站 ACP 不再丢失流式文本：模型输出按增量追加，重复或前缀相同的片段不会被吞掉。
- 入站 ACP 的工具调用按调用 ID 跟踪：同一轮里的多个工具各自保留名称和完整参数，并行工具的结果分别回填，回合结束时未完成的工具会得到最终状态。
- 入站 ACP v2：提示在专家就绪后才插入，专家启动失败时直接返回错误；关闭会话期间收到的提示返回 `-32800`，不会在会话关闭后执行；回合失败时 `state_update` 带 `error` 对象并隐去凭据；`session/new`、`session/resume` 拒绝未声明支持的 MCP 服务，`session/list` 校验 `cwd` 和 `cursor` 并按最近活动排序；工具调用后的文本使用新的消息 ID；回放包含正在生成的内容；切换专家后发送 `config_option_update`；`_meta` 键改为 `com.tencent.octop/agent`。
- 入站 ACP v1：回合失败时返回 JSON-RPC 错误，不再把错误文本当作正常回复。
- 出站 ACP 的 `acp_runner` 工具结果始终包含外部智能体的最终回答；回合因拒绝、输出上限、步数上限或取消而结束时会注明原因，`ACPErrors` 与 JSON-RPC 错误以文本返回，不再抛出。
- 停止托管回合、取消工具调用或 `max_runtime` 超时时会发送 `session/cancel`，并把待处理的权限请求答复为 `cancelled`，会话可继续用于下一条消息；超时结果附带已产生的内容，智能体尚未停止时会明确说明。
- 外部智能体在一轮内发起多个权限请求时，按工具调用 ID 分别等待和答复，不再答复到别的请求或卡住回合。
- 修复出站 ACP 的子进程生命周期：打开会话失败、关闭仍在运行的会话、并发首轮、进程退出和跨线程关闭时不再遗留子进程；空闲超过 30 分钟（`ACPConfig.idle_timeout_seconds`）的会话在下次使用时关闭。
- `memory_save` 支持用 `replace_path` 更正已确认的记忆。旧版本归档，只保留一条有效事实。目标失效时不会另存一条。
- 入站 ACP 的会话记录读写放到工作线程，历史会话较多时不再堵住 stdio 事件循环。
- 入站 ACP v2：`session/resume` 回放失败时恢复原来的工作目录。

### 变更

- 外部智能体不再继承宿主的 `OCTOP_*` 环境变量，工作区 `.env` 不能设置 `PATH`、`LD_PRELOAD`、`DYLD_*`、`NODE_OPTIONS` 等变量；`acp_runner` 的 `cwd` 必须位于专家工作区内，权限边界在会话打开时固定。
- 出站 ACP 免审批模式优先选择 `allow_once`；只向声明了 `http`/`sse` 能力的智能体发送对应的 MCP 服务；会话模式支持 `configOptions`（类别 `mode`）并跟踪智能体自行切换的模式，模式切换失败或会话无法恢复时在回合输出中提示；流式文本按增量追加。
- 将 `octop-memory` 最低版本从 `1.0.9` 提升至 `1.0.10`。

## [1.0.17] - 2026-12-24

### 新增

- `e2b_compat` 远端沙箱支持在暂停、认证或连接错误后自动重连，并对瞬时连接与 409 冲突错误进行退避重试；重连过程通过进程内与 Postgres 咨询锁串行化。

### 修复

- 主对话默认附带本轮开始的本地日期、星期、时间和时区，减少短确认问候与资料日期错位。时间说明不写入历史，可用 `inject_current_time=False` 关闭。
- 修复自动上下文压缩在中文等非 ASCII 场景下因按「字符 ÷ 4」低估 token 而迟迟不触发的问题（524K 窗口 + 0.70 阈值可能在溢出前无法触达）：计数改用非 ASCII、JSON 与工具 schema 感知估算，并在触发判定中以最近一轮模型回报的真实用量加上其后的新增消息增量来校准。

### 变更

- `cubesandbox` 与 `e2b_compat` extra 将 `e2b` 依赖放宽为 `>=2.64,<3`（`uv.lock` 保持锁定 2.64.0），避免下游解析受限。
- 发布流程文档：合并 release PR 前先在对话中确认（y/N），不再引导用户前往 PR 页面操作。

## [1.0.16] - 2026-12-18

### 新增

- 新增 `e2b_compat` 远程沙箱后端（安装 `octop-harness[e2b_compat]`，backend spec 使用 `{"type": "e2b_compat"}`），并提供沙箱探测、销毁与配置辅助接口。
- LangGraph 流支持宿主按原生 checkpoint 续跑中断的模型节点，复用原取消机制和文件变更窗口；增加手动续跑校验并过滤时间戳更新导致的重复工具结果。
- 优化上下文压缩默认策略（达到 80% 或 200k tokens 时触发，最多保留 15k）；手动 `/compact` 仅保留最近一轮用户对话，并在保存后缩略过大的工具返回结果（显式专家配置优先）。

### 修复

- 修复上下文压缩后，保留消息中的旧用量可能导致下一轮重复生成摘要、延迟回复的问题。
- 多模态消息仅用用户文字召回记忆，纯图片消息跳过文本召回，发给模型的请求保留结构化图片块。
- 补充 `tzdata`（`>=2026.2`）运行时依赖，修复无系统时区库环境下 `current_time` 报 `Unknown timezone` 的问题。

### 变更

- 将 `octop-memory` 最低版本提升至 `1.0.9`。
- 将 `agent-client-protocol` 升级至 `>=1.1.0` 并改用显式 schema 模型以适配新版 ACP 协议。

## [1.0.15] - 2026-12-09

### 新增

- 模型调用支持无状态 Responses API、动态凭证和过滤服务端不支持的参数。
- 新增 `on_aux_usage` 回调，可统计后台模型调用用量。
- ACP 审批卡展示命令和路径，宿主可用 `is_readonly_shell_command` 识别简单的只读命令。

### 修复

- CubeSandbox 将上传文件和命令生成的文件放入同一访客工作区，归档时可一并收集。
- 工作区支持查询文件元数据和按范围读取，读取大文件时可限制数据量。
- 流式调用取消或关闭时限制清理等待时间，恢复人工审批后的调用也支持取消。
- 重新应用安全策略时保留会话审批条件和额外工具，修正内置技能中过时的工具指引。

### 变更

- `octop-browser` 最低版本升至 `1.0.1`。

## [1.0.14] - 2026-12-02

### 新增

- 新增腾讯云 TokenHub 媒体生成服务，支持 3D 生成。
- MCP 工具可按连接器分组，并支持通过连接器元数据设置工具描述前缀。

### 修复

- 修复 OpenAI SDK 3.x 下创建 OpenAI 兼容模型时出现的 `Invalid timeout` 错误，保留既有连接、读取、写入和连接池超时设置（#336）。
- 更新 Kimi 搜索接口，支持显式选择服务区域。
- 插件重载、卸载或加载失败时清理子模块缓存，避免继续使用旧代码。

### 变更

- 将 `octop-memory` 最低版本提升至 `1.0.8`。

## [1.0.13] - 2026-11-26

### 新增

- 支持按专家配置记忆提取的保留规则和跳过规则。

### 变更

- 将 `octop-memory` 的最低依赖版本从 `1.0.6` 提升至 `1.0.7`。

### 修复

- 首次及后续动态挂载的 MCP 服务可在当轮显式选择；未选择的服务工具继续隐藏。
- `memory_search` 返回带图原话的文字，过滤图片引用和图片数据；跳过只有图片的命中。旧库原话索引待升级时，工具会显示升级提示，并保留已命中的长期记忆。
- `memory_get` 打开带图原始记录时保留文字和分页位置，纯图片摘录返回没有可用内容。
- 修复事件循环退出时同步关闭 SQLite checkpointer 可能触发的后台线程异常。

## [1.0.12] - 2026-11-26

### 新增

- 新增按回合限制 `allowed_tools` 的能力，并在工具执行入口强制执行。
- 新增只读记忆召回候选接口，宿主中间件可获取候选元数据。
- 新增 CubeSandbox 后端及工作区恢复能力，支持远程命令、虚拟文件系统和沙箱复用。
- 文件系统中间件按回合捕获文件写入前后状态，支持生成变更记录和恢复。

### 修复

- 将 `octop-memory` 最低依赖升级到 `1.0.6`。
- 修复记忆运行时对已移除 LangGraph 消息 reducer 的依赖。
- SQLite checkpoint 数据库损坏时，中止裁剪与 vacuum，避免继续破坏数据。
- 修复浏览器导航目标和 profile 名称的路径安全检查。
- 工具筛选时始终保留 `memory_save`。
- OBS 客户端改用单个秒级超时，并跳过 agents 目录中缺少 YAML frontmatter 的普通 Markdown。
- 托管 ACP 智能体初始化时保留 checkpointer，支持继续已有会话。

## [1.0.11] - 2026-11-17

### 新增

- 托管 ACP 回合可以带上本轮的 MCP 服务器、会话模式和附加提示。YOLO 会切到代理公布的免审批模式，并自动放行未被硬拦截的权限请求。代理拒绝这批 MCP 时，会话改为不带这些工具继续。

### 修复

- Memory 支持活动锁时，checkpoint 的执行、恢复和读写会避开宿主裁剪；取消或提前结束也会等图退出再放锁。直接改图（如分叉）可调用 `HarnessAgent.checkpoint_activity(thread_id)`。
- 最低依赖 octop-memory 1.0.5。定时裁剪跳过 PostgreSQL 共享表；宿主确认线程归属并暂停该线程后，可用离线接口按线程裁剪。SQLite 会把保留边界仍需要的旧消息并入边界 checkpoint，再删掉更早的父链。

## [1.0.10] - 2026-11-15

### 新增

- 每个 agent 可单独配置自动压缩的触发、保留和截断，也可关闭自动触发。`/compact` 和上下文溢出仍可摘要。
- 配置 `managed_runner` 后，该 agent 把每一轮转发给指定 ACP runner，不再进入模型循环。

### 修复

- OpenAI 兼容流式调用只保留最后一个 chunk 的 usage，避免累计 usage 被重复累加。

## [1.0.9] - 2026-11-10

### 新增

- MiniMax（国内站 / 国际站）供应商预设加入 MiniMax-M3 和 MiniMax-M3.1-Flash，上下文 1M，原生多模态。

### 修复

- `/compact` 写入的摘要事件带上 `cutoff_message_id` 和 `created_at_index`，与 deepagents 自动摘要一致：压缩后保留的消息不再带着已被摘要掉的对话所绑定的 Claude 推理块；截止点优先按消息 id 定位，仅在 id 找不到时才回退为「摘要 + 最新消息」。
- 已禁用的 skill 不再出现在系统提示词中；请求级 `skills` 过滤（包括 Ask/Plan 模式的 `skills=[]`）也作用于提示词。此前只拦截文件工具访问，模型仍能看到这些 skill。
- 存储的摘要截止点超出当前消息列表时，回退为「摘要 + 最新消息」，模型不再只看到旧摘要；切片不会从裸工具结果开始。
- 空闲维护时清理旧的 LangGraph checkpoint，默认保留每个线程最近 20 个及恢复依赖，跳过有待处理工作的线程。保留窗口、裁剪前备份及 VACUUM 仍可配置。
- `memory_save(content, topic, kind)` 支持 Fact、Preference、Decision、Task；中英文运行时规则引导当前对话模型直接选择类别，不额外调用分类模型。旧调用默认 Fact；连接不支持 kind 的旧 memory 库时，非 Fact 保存明确提示升级，不静默降级。需先合入并安装 memory 对应 API；保存 Task 不创建提醒，历史事实不变。

### 变更

- 要求 `deepagents>=0.7.35`，随之需要 langchain 1.4.9+、langchain-core 1.7.6+、langgraph 1.2.12+。主 agent 的模型拒答仍作为普通回复返回，不中断本轮；子 agent 拒答时，`task` 结果会说明拒答原因，不再是空字符串。系统提示词中 skill 段落的位置有变化，升级后第一轮提示词缓存会失效一次。
- SQLite checkpoint 裁剪默认只在首次清理前尝试备份，备份保留 7 天。空间不足或备份失败时继续裁剪，标记会阻止重复尝试。`always` 要求每次备份成功后才裁剪，`off` 关闭备份。
- LangGraph checkpoint 默认在调用退出时保存（`OCTOP_CHECKPOINT_DURABILITY=exit`），减少中间步骤的写入。若进程在一轮进行中被强制终止，该轮尚未落盘的消息、工具结果和执行进度会丢失，已产生的外部工具副作用可能仍在。设 `OCTOP_CHECKPOINT_DURABILITY=async` 可恢复按步骤异步保存，也可设为 `sync` 按步骤同步保存。

## [1.0.8] - 2026-11-05

### 新增

- 文件工具接受工作区相对路径。`base_dir` 从文档所在目录解析路径，`execute` 的 `cwd` 只作用于这一条命令。
- 新增腾讯云 TokenHub 供应商预设，并在 TokenHub、Token Plan、企业版 Token Plan 和混元 Token Plan 中加入 HY4 模型。

### 修复

- 每轮模式提示、队友名单和决策短名单放在用户消息之后，系统提示和核心工具列表保持可缓存。以 `[turn note]` 或 `[本轮说明]` 开头的用户消息仍视为用户原文。
- OpenAI 兼容请求去掉内联的 office 和 PDF 文件块，图片保留。
- 召回追加在用户原文和附件之后，以带来源和角色标记的历史引用隔离旧问题和指令；冻结每轮快照，保留已有 checkpoint 的精确重放和请求公共前缀（TencentCloud/Octop#2043）。
- 召回 DEBUG 日志附完整查询长度和 SHA-256 指纹，长查询可检索、对账，无需输出查询原文（TencentCloud/Octop#811）。
- 记忆运行时关闭后，等待已提交的后台采集、提炼和维护任务完成再释放数据库，避免数据库已关闭错误和对话记忆丢失；同时覆盖配置变更前的旧中间件及图构建前的会话提炼（TencentCloud/Octop#484）。

### 变更

- 技能位置提示里 `.octop/skills` 排在最前。同名冲突仍由最后加载的来源覆盖。
- 未打分的决策轮次保持同一份可缓存系统提示和核心工具列表。打分服务不可达时，完整目录留在本轮说明里。

## [1.0.7] - 2026-11-04

### 修复

- 将 octop-memory 最低依赖提高到 1.0.3，确保后台手动文档审核入口可用，并带入长会话分批提炼、游标持久化及未决审计状态修复。
- OpenSandbox 可以创建、删除和移动工作区路径。专家启动、技能卸载和工作区重命名不再因为沙箱没有这些操作而失败。

### 变更

- SearchFree 网页搜索的默认 `search_depth` 从 `advanced` 改为更快的 `basic`，仍可显式选择 `advanced`。

## [1.0.6] - 2026-11-01

### 新增

- 回复和可见思考固定使用配置的语言，并排在工作区记忆之后。

### 修复

- 经 `call_deferred_tool` 调用的可用核心工具会直接执行；已禁用的工具仍然不可用。
- 记忆模型因 temperature 被拒绝时，省略 temperature 再试一次（TencentCloud/Octop#835）。
- 压缩摘要只发送更短的历史；仍然放不下时才用占位内容。
- 只有文件名的 glob 必须带路径。
- LLM HTTP 调用带有显式超时，上游挂起不会一直卡住本轮。

### 变更

- `HttpDecisionClient` 在非 strict 模式下，传输或 HTTP 失败重试后抛出 `DecisionRequestError`，不再返回空结果。
- `desktop` 与 `all` 的 Pillow 下限改为 `>=13.0.0`，避开 12.3.0 及更早版本的图片解码漏洞。

## [1.0.5] - 2026-10-24

### 新增

- 可选网页搜索：you.com、腾讯元宝 SearchPro、DeepSeek Search。
- 新增 `ManagedMCPClient`，支持持久 MCP 会话。
- 刷新腾讯云 HAI 预设，DeepSeek Flash 标为多模态。

### 修复

- MCP 工具失败改为工具错误结果，本轮继续，并保留参数 schema。
- HITL 恢复时保留请求身份、工具选择和语言。
- 决策筛选保留发文件、浏览和截图工具。
- 提前结束 agent 流时关闭内层生成器，避免 ContextVar 报错。
- 修复中文 Windows 下 shell 的 UTF-8 输出被丢弃。

### 变更

- 记忆开关决定 `USER.md` / `MEMORY.md` 只读还是可编辑，并可用 `manual_document_policy` 覆盖。

## [1.0.4] - 2026-10-16

### 新增

- 插件系统支持 channel 类型：插件可注册通道实现及展示元数据，宿主按注册所有权收集；同类型冲突时保留先注册的通道。
- 可选决策模型在主模型开口前筛选技能、工具和队友；决策调用失败时保留完整目录。后续轮次打分时带上最近对话，状态预算溢出时仍保留最新消息。
- `USER.md` 与 `MEMORY.md` 由用户手动维护，文件工具禁止 Agent 写入；首次引导只引导用户填写档案。两份文档每个会话加载一次并复用快照，手动修改对新会话生效。用户说「记住」时通过 `memory_save` 写入 octop-memory，并依赖 `octop-memory>=1.0.2`。
- 记忆写入或晋升后与当前手动文档核对。召回按实际会话快照过滤重复；明确冲突以手动文档为准并转为候选审核，同时提示用户。

### 修复

- 本地 Laya 的 CPU 决策批次可能需要约二十秒，通用十五秒客户端超时会导致反复回退到未变更结果；放宽该超时以便批次完成。

### 变更

- 工作区上下文复用 deepagents 原生 `MemoryMiddleware` 的读取、会话快照、提示词格式和缓存断点。加载器只包裹文件内容，`MEMORY.md` 写保护并入现有 `FilesystemGuardMiddleware`，移除单独的记忆规则模块。
- 模型重试耗尽后抛出异常（`on_failure="error"`），由 checkpoint 与宿主记录失败；沿用原有重试判定、次数与退避。团队任务捕获 SDK 异常并释放任务锁；自动失败通知不进入记忆采集。

## [1.0.3] - 2026-10-14

### 新增

- `MemoryMiddleware.pause_background` 支持宿主按专家暂停并排空后台记忆任务，供备份恢复使用。
- 记忆辅助调用使用独立 SDK 实例控制重试次数与退避；回退时重新计算目标模型参数，不携带首选模型的厂商扩展，避免影响主聊天（TencentCloud/Octop#1360）。
- 记忆辅助调用可配置客户端兜底 `memory_aux_max_tokens`（提炼预算仍走 `memory_extract_max_tokens`），以及 OpenAI 兼容端点的 `memory_aux_extra_body`。显式 `extra_body` 覆盖 `memory_aux_thinking` 生成的同名键。
- OpenAI 兼容模型支持按模型选择 Chat Completions 或 Responses API，并可显式开启受限的 Responses → Chat Completions 回退。

### 修复

- ChatGPT Codex 端点使用无状态流式 Responses 请求，将主系统提示词映射到 instructions，后续系统消息保留为 developer；显式 instructions 原样保留，并保留多轮工具历史；将 langchain-openai 最低版本提高至 1.3.3，避免无状态历史引用未存储条目。
- 减少启动和对话过程中的重复诊断日志，保留需要关注的错误与告警。

## [1.0.2] - 2026-10-09

### 修复

- 将 `deepagents` 下限提高到 `>=0.7.16`，接入上游同路径并行 `edit_file` / `write_file` 防护（langchain-ai/deepagents#6446）。
- 记忆辅助调用可单独配置读取超时。提炼输出预算写入 memory runtime 的 `extraction.max_tokens`（提取器总会自带预算，客户端兜底覆盖不到）。OpenAI 兼容端点在 `auto` 下对 Qwen3 / QwQ / DeepSeek-R / reasoner 默认关闭深度思考（TencentCloud/Octop#1360）。
- 小时增量 vacuum 预算提高到 5000 页，大批删除后的 freelist 可在数小时内回收，而不是数周。

## [1.0.1] - 2026-10-03

### 新增

- PII 可识别大陆手机号与 18 位居民身份证。
- 子树专家支持 `explicit_virtual_paths`，由调用方自行转换虚拟路径。
- 新增讯飞星辰 Token Plan 供应商预设。

### 修复

- 子 Agent 仅在真正重名时告警。
- 模型和路径错误回传给 Agent，不再整轮中止。
- 修复 S3 / Postgres workspace 与 deepagents 0.7 的兼容，文件不再摊平到存储根。
- Docker 每次执行刷新全局环境。
- 流式 thinking / text 块不再导致协议投影崩溃。

### 变更

- 发版时同步检查多语言 README 版本。
### Added

- PII protection detects mainland China mobile numbers (common 13-19
  prefixes, optional ``+86`` / ``0086``) and 18-character resident IDs with
  a known province code, 1900-2099 birth date, and a valid checksum.
  Existing ``pii_strategy`` / ``pii_surfaces`` apply; 15-digit IDs and other
  countries’ numbers are out of scope.
- Optional ``explicit_virtual_paths`` for subtree experts: shell command,
  environment, and stdout are left unparsed; callers convert one virtual
  absolute path through ``virtual_to_native_path``. Default stays off.
- Bundled provider templates: iFlytek Astron MaaS Token Plan preset
  `iflytek-astron-token-plan` (Spark-X2.5 first; Kimi-K2.6 and Qwen3.5/3.6 marked
  image-capable), with an `iflytek.svg` logo.

### Fixed

- Workspace subagent loading no longer logs a spurious ``Duplicate subagent
  name`` warning when the same ``.octop/agents/*.md`` definition is discovered
  through both the legacy ``agents/`` root and the canonical
  ``system_files_path`` root; the warning now only fires for genuine name
  collisions between different files.
- Leftover Windows absolute paths in filesystem tool calls (``D:\\octop-data\\…``)
  are rewritten onto the current storage root when the same suffix exists, and
  still soft-fail to the model when they do not — they no longer abort the turn
  as a generic model-call failure.
- S3 backend resolution always uses the bundled boto3 implementation, which
  speaks deepagents 0.7 (`WriteResult` / `ReadResult` / `ls` / `glob` /
  `grep`). The `deepagents-backends` 0.2 S3 client is no longer preferred —
  it still passes the removed `files_update` keyword and cannot list or read
  under 0.7. Community path-style aliases (`s3_force_path_style` /
  `force_path_style` / `path_style`) map to `addressing_style="path"`.
  Custom endpoints default to SigV4 + path-style, disable optional CRC
  checksums, and fall back ListObjectsV2 → ListObjects / GetObject when the
  store rejects a header or signature flavour.
- Postgres backend specs accept a libpq `connection_string` / `dsn` and drop
  unknown keys instead of raising `TypeError` on `PostgresConfig`.
- Postgres workspace I/O uses a bundled `psycopg` backend that speaks
  deepagents 0.7 (`WriteResult` / `ReadResult` / `ls` / `glob` / `grep`).
  Probe performs a real write→read→delete round-trip; the table is created
  on first use.
- COS / S3 / OSS / OBS / Postgres workspaces no longer flatten files onto
  the storage root. Agent files live under `/.octop/workspaces/<id>/` so
  listing `/` shows workspace folders, then the workspace tree. Host
  paths such as `~/.octop/agents/<id>` are remapped onto that virtual
  folder and are not stored as object keys.
- Docker execution reloads the global environment file even when a same-size edit or atomic replacement preserves its modification timestamp, avoiding stale injected values.
- Streamed content blocks (Anthropic thinking / text, OpenAI Responses) no
  longer crash chunk projection: list-typed ``AIMessageChunk.content`` is
  normalized per block (thinking → reasoning, text → token) instead of raising
  ``TypeError`` in ``ThinkSplitter.feed``. Plain ``str`` content is unchanged.

## [1.0.0] - 2026-09-24

### 新增

- 首个 1.0.0 正式版本发布到 PyPI。

### 变更

- 对齐 Octop：引入 `develop` 集成分支策略；禁止直推 `main`/`develop`；发版后由 `sync-main-to-develop.yml` 同步；新增 `/publish` skill（发版同步 CHANGELOG / README）。



### Fixed

- Built-in tools soft-fail instead of aborting the agent turn: ``web_fetch``
  (non-http(s) / oversized body), ``current_time`` (unknown timezone),
  ``desktop_screenshot`` (capture ``RuntimeError``), ``acp_runner`` (missing
  ``thread_id`` on close/stream), and local ``execute`` (non-positive timeout).
- Filesystem tools: ``Path ... outside root directory`` ``ValueError`` from
  deepagents ``FilesystemBackend`` is softened by ``FilesystemGuardMiddleware``
  (always mounted) into a ``ToolMessage(status="error")`` so ToolNode does not
  abort the agent turn; deny-path rules still apply when permissions are set.
