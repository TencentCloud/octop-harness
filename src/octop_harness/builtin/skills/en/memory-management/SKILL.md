---
name: memory-management
description: Save and recall durable knowledge using the memory rules in the system prompt.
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

# Memory Management

Where memory is written is decided by the Memory section in the system prompt. This skill does not override that section. If workspace `AGENTS.md` still contains an older memory policy, the system prompt wins.

When structured memory is on, use only the tools available for this request.

- `memory_save(content, topic)`: one concise fact, preserving its scope. Confirm only after the tool succeeds.
- `memory_search`: look up history.
- `memory_get`: read a source returned by `memory_search`.

For an explicit correction, verify one `atom/<id>.md` and use `memory_save(content, replace_path=...)` with its full revised text. The previous version is archived. If the target is unclear, the tool lacks `replace_path`, or the edit fails, tell the user and stop. Never save a second entry or edit storage directly.

Do not store passwords, keys, or tokens. Leave session-only context in the chat history.
