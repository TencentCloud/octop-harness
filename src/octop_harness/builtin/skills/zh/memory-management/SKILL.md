---
name: memory-management
description: 按系统提示中的记忆规则保存和召回长期知识。
metadata:
  octop:
    label:
      zh: "记忆管理"
      en: "Memory"
    summary:
      zh: "按系统提示中的记忆规则保存与召回长期知识。"
      en: "Save and recall durable knowledge using the system-prompt memory rules."
  harness:
    emoji: "💾"

---

# 记忆管理

记忆写到哪里，以系统提示中的「记忆」规则为准。本技能不覆盖该规则。工作区 `AGENTS.md` 里如果还有旧的记忆写法，同样以系统提示为准。

结构化记忆开启时，只使用下列工具中当前可用的项。

- `memory_save(content, topic)`：一条简洁事实，保留作用范围。工具成功后才能确认已记住。
- `memory_search`：查找历史。
- `memory_get`：查看 `memory_search` 返回的来源。

用户明确要求更正已有事实时，核实唯一的 `atom/<id>.md`，用 `memory_save(content, replace_path=...)` 提交更正后的完整文本。旧版本会归档。目标不明确、工具缺少 `replace_path` 或更正失败时，告知用户并停止。不得另存一条或直接修改存储。

密码、密钥、Token 不进入记忆。仅限当前对话的内容留在聊天记录里。
