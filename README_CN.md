<div align="center">
  <img src="assets/images/banner.jpeg" alt="Octop Harness" width="600" />
  <h1>Octop Harness</h1>
</div>

<p align="center">
  <strong>基于 Harness Engineering 理念工程化落地的生产级 Agent 运行时。</strong>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-blue?logo=python&logoColor=white" /></a>
  <a href="https://github.com/TencentCloud/octop-harness/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green" /></a>
  <a href="https://pypi.org/project/octop-harness/"><img src="https://img.shields.io/pypi/v/octop-harness" alt="PyPI" /></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Code Style: Ruff" src="https://img.shields.io/badge/code%20style-ruff-000000?logo=ruff&logoColor=white" /></a>
  <a href="https://github.com/TencentCloud/octop-harness"><img alt="GitHub stars" src="https://img.shields.io/github/stars/TencentCloud/octop-harness?style=social" /></a>
</p>

<p align="center">
  <a href="#什么是-octop-harness">什么是 Octop Harness？</a> ·
  <a href="#为什么选择-octop-harness">为什么选择 Octop Harness？</a> ·
  <a href="#如何使用">如何使用</a> ·
  <a href="#文档">文档</a>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>中文</b>
</p>

---



## 什么是 Octop Harness？

**octop-harness** 是一套基于 Harness Engineering 理论构建的生产级 Agent 运行时。它的核心，是对 [deepagents](https://github.com/langchain-ai/deepagents) 的一层轻量、面向生产的**封装与工程化实践**——基于 deepagents 优雅的 `create_deep_agent` 原语，在其之上包装生产环境真正需要的一切：多供应商模型路由、持久化记忆、浏览器/搜索工具、多 Agent 注册表、可插拔存储后端，以及一个终端 CLI。

> 💜 **致敬 deepagents。** octop-harness 站在 [deepagents](https://github.com/langchain-ai/deepagents)（LangChain 团队出品）的肩膀上。我们的 `HarnessAgent` 最终会委托给 `deepagents.create_deep_agent`，其余——模型路由、后端、分层记忆、Agent 注册表、CLI 与 ACP——都是我们在其之上补充的工程能力。deepagents 提供了智能体的根基，Harness 为它安了一个能落地的"家"。



## 为什么选择 Octop Harness？


|     | 特性                     | 说明                                                                                    |
| --- | ---------------------- | ------------------------------------------------------------------------------------- |
| 🧩  | **构建于 deepagents 之上** | 对 `deepagents.create_deep_agent` 的忠实、生产级封装 —— 致敬 deepagents 项目                       |
| 🔀  | **模型路由**               | `ChatModelFactory` 支持 OpenAI、Anthropic、AWS Bedrock，以及 17 个可编辑的供应商预设                   |
| 🧠  | **持久化记忆**              | 内置 [octop-memory](https://github.com/TencentCloud/octop-memory) 中间件，支持 L0→L3 分层蒸馏 |
| 🛠️ | **丰富工具集**              | 开箱即用的浏览器自动化、网页搜索、文件操作、子 Agent 与 MCP 工具                                                |
| 🗂️ | **多 Agent 注册表**        | `AgentManager` 可在单个进程中托管多个彼此隔离的 Agent                                                 |
| 💾  | **可插拔后端**              | 本地目录、S3、COS 或 PostgreSQL 均可作为 Agent 工作区                                               |
| 🔌  | **ACP 集成**             | 提供 stdio ACP 服务，让 IDE / 终端 AI 直接驱动你的 Agent                                            |
| 🔒  | **安全内建**               | 工具护栏、文件系统权限与敏感信息脱敏                                                                    |
| 💬  | **Teams**              | 面向 Agent 间消息的 peer inbox                                                              |
| ⌨️  | **终端 CLI**             | 交互式对话、供应商 / 技能配置与 Agent 管理                                                            |




### 核心技术


| 层级           | 技术                                                                             |
| ------------ | ------------------------------------------------------------------------------ |
| **语言**       | Python 3.12+                                                                   |
| **Agent 内核** | [deepagents](https://github.com/langchain-ai/deepagents)（`create_deep_agent`） |
| **图运行时**     | LangGraph + SQLite 检查点                                                         |
| **模型路由**     | `ChatModelFactory`（OpenAI / Anthropic / Bedrock + 17 个预设）                      |
| **记忆**       | [octop-memory](https://github.com/TencentCloud/octop-memory) 中间件           |
| **浏览器 / 搜索** | [octop-browser](https://github.com/TencentCloud/octop-browser) + 网页搜索      |
| **工作区**      | `BackendWorkspace`：本地 / S3 / COS / PostgreSQL                                  |
| **ACP**      | agent-client-protocol                                                          |
| **构建 / 质量**  | hatchling · ruff · mypy · pytest                                               |




### 功能特性



#### Agent 运行时

- `HarnessAgentManager` —— 持有 Agent 注册表，可在单个进程中创建、列举与流式调用多个 Agent。
- `HarnessAgent` —— 提供 `call`、`stream`、`stream_events`、`aget_history` 与 `cancel`。
- 主对话默认附带本轮开始的日期、星期、时分和时区。使用 `default_timezone` 或系统本地时区，工具调用期间保持一致，显式恢复任务时刷新。时间说明只随请求发送，不写入历史。设置 `HarnessAgentConfig(inject_current_time=False)` 可关闭说明并保留 `current_time` 工具。
- 通过 LangGraph `AsyncSqliteSaver`（或 octop-memory 检查点）实现可恢复对话。



#### 模型路由与供应商

- `ChatModelFactory` 将模型名解析为对应的客户端。
- 一等供应商：**OpenAI**（含通过 `base_url` 兼容的 OpenAI 接口）、**Anthropic**、**AWS Bedrock**（可选 `[bedrock]` 扩展）。
- 17 个可编辑的供应商预设，含混元、Kimi、GLM、DeepSeek、MiniMax、Moonshot 等。



#### 分层记忆
- `MEMORY.md` 是强记忆，`USER.md` 是用户档案。每个会话首次加载全文快照，后续复用 checkpoint 中的快照；修改对新会话生效。结构化记忆开启时，这两份文档由用户手动维护，Agent 文件工具只读，「记住」走 `memory_save`。结构化记忆关闭时，Agent 用文件工具直接修改这两份文档，删除和移动仍被拦住。`manual_document_policy` 默认 `auto`，跟随这个开关；设为 `user` 时始终由用户维护，设为 `agent` 时即使记忆开启也允许 Agent 修改。规则由编译进系统提示的记忆段决定，并优先于工作区 `AGENTS.md` 里的旧写法。
- 工作区上下文的统一读取、session 快照、提示词格式和缓存断点复用 deepagents 原生 `MemoryMiddleware`。模板更新不覆盖已有用户文档。
- 普通记忆写入和自动晋升后，通过 `BackendWorkspace` 读取当前手动文档做核对，不刷新聊天快照。明确冲突以手动文档为准：旧 Atom 软停用，替代事实转 candidate，原证据保留；`memory_save` 会提示冲突或检查未完成。重复 Atom 保留，仅对已包含相同信息的会话快照抑制召回。语义不确定/模型不可用时不强制停用，宿主应展示待核对状态。文件工具防护不替代宿主的 shell/OS 权限策略。
- 用户说「记住」时，Agent 使用 `memory_save(content, topic, kind)` 直接保存到 octop-memory；当前对话模型选择 Fact、Preference、Decision 或 Task，不增加分类模型调用。省略仍为 Fact，类别与主题、实体类型分别处理。分类保存依赖配套且尚未发布的 memory `save(kind=...)` API；连接旧版时会明确提示升级，不静默降级为事实。应先发布并接入 memory；在支持该 API 的版本发布前，依赖声明保留现有正式版。历史事实不变，保存 Task 不创建定时提醒。`memory_search` / `memory_get` 用于补充历史召回。
- 更正已有事实时，用 `memory_search` 和 `memory_get` 核实 `atom/<id>.md` 路径，再调用 `memory_save(content="更正后的完整文本", replace_path=path)`。旧版本归档，只保留一条有效事实。路径不存在或已失效时不会新增记忆。若工具缺少 `replace_path`，应告知用户无法更正并保持原记录不变。
  CI 分别验证已发布记忆库的兼容行为，以及固定到配套 memory PR 源码 revision 的分类契约。
- 可信 Python 宿主可用 `HarnessAgentConfig(memory_embedding_config={"enabled": True, "provider": "onnx", "model": "/本地编码器目录", "dimensions": 768, "directory": "/私有索引目录"})` 启用本地向量召回。
  需要支持 ONNX 的 `octop-memory[chroma]` 以及 `onnxruntime`、`tokenizers` 和 `numpy`。1.0.9 版尚未提供 ONNX 编码器。`dimensions` 按编码器实际输出维数填写。每个模型都应使用可信本地目录，内含 `tokenizer.json` 和 `model.onnx` 或 `onnx/model.onnx`。加载时不会自动下载文件。
  选项默认关闭，JSON 不导入也不导出，每次启动需由宿主传入。不支持的提供方或缺少 ONNX 支持的记忆库会在启动时报错。替换编码器时更新 `revision`。已有记忆可在维护窗口运行 `agent.memory.managed_embedding.sync()` 建索引，随后用 `sync(status_only=True)` 检查待处理及过期条目。
  按模型要求选取池化方式，默认 `pooling="mean"`，需要首个词元时设为 `pooling="cls"`。启用 CLS 池化、`contextual_query=True` 或 `reranker={"model": "/本地重排器目录", "threads": 2}` 时，宿主会在打开模型和索引前检查记忆库能力，并在启动错误中列出缺失项。旧版 ONNX 仍可使用均值池化并关闭上下文查询和重排。变更配置后需新建运行时，最后一个共享实例关闭时释放索引。
- 自动召回在每轮首次调用模型前冻结，以带 source/role 标记的历史引用追加在当前用户原文和附件之后，让公共请求前缀尽可能延伸到完整用户输入。系统规则禁止把引用里的旧问题当成新请求；系统提示在各轮保持稳定，工具续跑和后续轮次复用历史快照，不刷新先前的召回。checkpoint 精确重放已有 v1 快照，聊天历史和记忆采集仍保留用户原文。
- 排查召回时，将 `octop_harness.middleware.memory` 日志级别设为 DEBUG。`recall_inject` 会记录 `query_chars` 和 `query_sha256`：对实际传入 recall 的完整查询去除首尾空白后，以 UTF-8 计算 SHA-256，取前 16 位十六进制字符。按同样方法计算疑似查询的指纹即可检索、对账；长查询不会在计算前被截断，日志不输出查询原文。
- `HarnessAgentConfig(memory_recall_inject_enabled=False)` 可关闭新的自动召回，保留记忆工具和旧回合快照的精确重放。
- 通过 `HarnessAgentConfig(middleware=[...])` 注册的宿主中间件位于 `MemoryMiddleware` 之后，可在 `before_model` 中调用 `octop_harness.middleware.get_recall_candidates(message)`，以只读形式获取本轮私有自动召回的 `RecallCandidate` 元组（含 `atom_id`、1-based `rank`、`layer`、`role_hint`、`timestamp_iso`），便于宿主在外挂共享知识源时做同源去重与预算控制。本轮召回为空时返回 `()`，未启用自动召回、旧版快照或消息被改写失效时返回 `None`。注意应在 `before_model` 而非 `wrap_model_call` 中读取，因为 `MemoryMiddleware` 会在 `wrap_model_call` 重放并剥离私有快照元数据。

- 对话经采集策略过滤后记录为 **L0 原始事件**，再异步蒸馏为 **L2 原子**（`AtomCard`）与 **L3 实体页**。系统运行报错不进入记忆，正常排障经验和用户明确记忆请求仍可保存。
- 模型重试耗尽后抛出异常；重试范围沿用 LangChain 默认判断，次数与退避参数保持原配置。调用方需处理 `call()` / 流式调用的异常；checkpoint 保留失败任务，不添加合成助手回复。宿主单独展示错误；团队自动失败通知设置 `configurable.octop_memory_capture_exclude=true`，避免诊断信息被采集为记忆。
- 定时 checkpoint 裁剪只用于 SQLite。PostgreSQL 的 checkpoint 表由多个 agent 和宿主共用。宿主在核实线程归属、暂停该线程在所有宿主上的执行、恢复和分叉后，可以离线裁剪该线程。
- 配套 Memory 提供 `acheckpoint_activity(thread_id)` 时，Harness 会在调用、流式执行、HITL 恢复、历史读取和状态更新的完整期间持有活动锁；取消时先等已接受的保存操作结束，拒绝晚到的保存任务；v3 流跨多次拉取保持同一作用域，直到结束或中止。宿主直接使用 `agent.graph` 时，应以 `async with agent.checkpoint_activity(thread_id)` 包住完整读写（包括分叉的源历史读取），也可调用 `octop_harness.memory.checkpoint_activity(checkpointer, thread_id)`。共享这些线程的全部运行实例升级并参与协调后，宿主才能启用 PG 定时裁剪；旧 Memory 保持兼容，但不提供此协调保证。
- 由 octop-memory 中间件驱动，记忆随工作区一同迁移。



#### 工具与技能

- 内置工具：浏览器（octop-browser）、网页搜索、文件、子 Agent 与 MCP 工具。
- 技能来自 deepagents 的 skills 中间件，可通过 CLI 按 Agent 管理。



#### 多 Agent 与协作

- 通过 `AgentManager` + `registry` 在单进程内托管多个隔离 Agent。
- **Teams** peer inbox 用于 Agent 间消息互通。
- **ACP** stdio 服务，供外部 IDE / 终端 AI 调用你的 Agent。



#### 安全

- `SecurityPolicy` 提供工具护栏、文件系统权限（`FilesystemPermission`）与敏感信息脱敏中间件。
- 敏感信息检测覆盖 API Key、中国大陆手机号（常见 13-19 号段，可带 `+86` / `0086`）及省份代码、1900-2099 出生日期和校验位均有效的 18 位居民身份证号，沿用 `pii_strategy` 与 `pii_surfaces`；不识别旧版 15 位身份证号或其他国家的号码。



#### CLI

`octop-harness` 提供：`init`、`chat`、`agent`、`config`（如 `config provider add`）、`skill`、`update`。

## 如何使用

当前版本：**1.0.20**。更新内容见[发布说明](CHANGELOG.md)。



### 环境要求

- **Python 3.12+**
- 一个模型供应商的 API Key（OpenAI / Anthropic / Bedrock / 兼容接口）



### 1. 安装

```bash
# 核心 SDK —— Agent 运行时、模型路由、工具、技能、后端
pip install octop-harness

# 附带终端 CLI —— 交互式对话、配置、技能管理
pip install octop-harness[cli]

# 多个 extras —— 同一对方括号内用逗号分隔（建议给 shell 加引号）：
pip install 'octop-harness[object-storage,desktop]'
pip install 'octop-harness[cli,all]'
```

按需安装的 optional extras（缺包时在用到对应功能时才会报错并提示安装命令）：


| Extra             | 用途                                                       |
| ----------------- | -------------------------------------------------------- |
| `cli`             | 终端 CLI（`octop-harness`）                                  |
| `bedrock`         | AWS Bedrock 供应商                                          |
| `object-storage`  | 腾讯云 COS + 阿里云 OSS + 华为云 OBS SDK                          |
| `desktop`         | 桌面截图 / 键鼠（`mss`、`pynput`、`pillow`）                       |
| `web-search-all`  | 全部网页搜索后端（Tavily / Brave / Google）                        |
| `remote-backends` | Postgres 工作区后端（`psycopg`）。S3 使用内置 boto3 后端。 |
| `observability`   | Langfuse                                                 |
| `acp`             | ACP agent runner                                         |
| `all`             | 上面全部**库功能** extras（**不含** `cli`；两者都要则用 `[cli,all]`）      |




### 2. 初始化与配置

```bash
octop-harness init
octop-harness config provider add   # 选择供应商并粘贴你的 Key
```



### 3. 对话

```bash
octop-harness chat
```



### 编程式使用

```python
from octop_harness import HarnessAgentManager, HarnessAgentConfig, ProviderConfig, ChatRequest

manager = HarnessAgentManager()
agent: HarnessAgentConfig = manager.create_agent(
    name="assistant",
    provider=ProviderConfig(name="openai", api_key="sk-..."),
    model="gpt-4o",
)
request = ChatRequest(message="用一段话总结 Harness 理论。")
async for chunk in agent.stream(request):
    print(chunk.delta, end="")
```

`await agent.adelete_thread(thread_id)` 会关闭当前 Agent 在该线程启动的出站 ACP runner，即使未启用检查点也会关闭。只想关闭会话、保留检查点时，可以在对应的 `ACPService` 上调用 `await service.close_thread_sessions(thread_id=thread_id)`。两种操作都会保留已保存的 ACP 会话 ID。

### 模型中断后继续执行

使用 LangGraph 协议时，宿主可在 `request.metadata["octop_turn_id"]` 中设置服务端生成的轮次 ID，并给 `agent.stream` 传入同步回调 `on_model_failure`。回调接收异常和断点摘要。对于可恢复的异常，返回等待秒数，超过本轮预算时返回 `None` 让原异常继续抛出。等待结束后，协议再次核对唯一待执行的模型节点，使用空输入续图，向宿主发送 `turn.retrying` 进度事件。

用户事后手动继续时，宿主重新校验身份与工具权限，沿用原线程，分配新轮次 ID，消息列表传空，`resume_checkpoint` 只能使用服务端保存的断点摘要。审批仍走 `resume_hitl`。本功能需要启用 checkpointer 并保证每个线程同时只有一个执行者。

## 文档

- [什么是 Octop Harness？](#什么是-octop-harness)
- [为什么选择 Octop Harness？](#为什么选择-octop-harness)
- [如何使用](#如何使用)
- [文档](#文档)



### CLI 参考


| 命令                     | 说明                                |
| ---------------------- | --------------------------------- |
| `octop-harness init`   | 初始化工作区与配置                         |
| `octop-harness chat`   | 与 Agent 交互式对话                     |
| `octop-harness agent`  | 创建、列举与管理 Agent                    |
| `octop-harness config` | 供应商 / 模型配置（`config provider add`） |
| `octop-harness skill`  | 按 Agent 启用 / 停用技能                 |
| `octop-harness update` | 检查并安装更新                           |




### 项目结构

```
src/octop_harness/
  agent.py          对 deepagents.create_deep_agent 的封装门面
  manager.py        AgentManager —— 多 Agent 注册表
  config/           配置、供应商与模型预设
  llm/factory.py    ChatModelFactory —— 模型路由
  backends/         BackendWorkspace —— 本地 / S3 / COS / Postgres
  builtin/          工具 + 技能 + 种子文件
  middleware/       model_router, skill_filter, tool_guard, memory, pii, ...
  memory/           MemoryRuntime（octop-memory 封装）
  protocols/        langgraph / openai / mcp 流式协议
  acp/              ACP stdio 服务
  teams/            peer inbox
  cli/              终端 CLI
```



### 开发

**环境要求：** Python 3.12+、[uv](https://docs.astral.sh/uv/)

```bash
make install          # pip install -e ".[cli,dev]"
make all              # 格式化 + 类型检查 + 测试
```



## 🤝 贡献

1. Fork 本仓库
2. 创建特性分支（`git checkout -b feature/amazing-feature`）
3. 提交前运行 `make all`
4. 向 `main` 发起 Pull Request

模块边界与编码规范见 [AGENTS.md](AGENTS.md)。

分支、PR 与发版流程见 [CONTRIBUTING.md](CONTRIBUTING.md)（`release/*` → `main` 合并后自动发布到 PyPI）。

## 🔗 相关项目


| 项目                                                                 | 说明                               |
| ------------------------------------------------------------------ | -------------------------------- |
| [deepagents](https://github.com/langchain-ai/deepagents)           | Harness Agent 所封装的智能体根基 —— ❤️ 致敬 |
| [octop-memory](https://github.com/TencentCloud/octop-memory)   | 支撑分层记忆的记忆系统                      |
| [octop-browser](https://github.com/TencentCloud/octop-browser) | Agent 使用的 CDP 浏览器自动化             |
| [octop-gateway](https://github.com/TencentCloud/octop-gateway) | 多平台 IM 通道桥接                      |
| [Octop](https://github.com/TencentCloud/Octop)                     | 组合 Harness 技术栈的自托管助手             |




## 📄 许可证

本项目基于 [MIT 许可证](LICENSE) 开源。

## ✨ 贡献者

感谢所有贡献者：

<a href="https://github.com/TencentCloud/octop-harness/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=TencentCloud/octop-harness" />
</a>
