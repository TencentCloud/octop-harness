"""请求级任意 JSON 扩展在进程内工具与脚本子进程之间的透传。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

# LangGraph ``RunnableConfig.configurable`` 中保存本轮扩展快照的键。
OCTOP_EXTENSIONS_CONFIG_KEY = "octop_extensions"
# 每次脚本子进程局部环境中保存紧凑 UTF-8 JSON 的变量名。
OCTOP_EXTENSIONS_ENV = "OCTOP_EXTENSIONS_JSON"


def current_extensions() -> Any:
    """返回当前回合扩展快照的深拷贝;缺省和显式 ``null`` 均返回 ``None``。"""
    from octop_harness.middleware.runtime import current_configurable

    return deepcopy(current_configurable().get(OCTOP_EXTENSIONS_CONFIG_KEY))


def resolve_turn_extensions_env(base_env: Mapping[str, str]) -> dict[str, str]:
    """基于静态环境副本注入本轮扩展,不修改调用方传入的映射。

    缺省扩展会删除同名变量,显式 ``null`` 则注入字符串 ``"null"``;
    其他合法 JSON 值使用保留 Unicode 的紧凑格式序列化。
    """
    env = dict(base_env)
    from octop_harness.middleware.runtime import current_configurable

    configurable = current_configurable()
    if OCTOP_EXTENSIONS_CONFIG_KEY not in configurable:
        env.pop(OCTOP_EXTENSIONS_ENV, None)
        return env
    env[OCTOP_EXTENSIONS_ENV] = json.dumps(
        configurable[OCTOP_EXTENSIONS_CONFIG_KEY],
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    return env


__all__ = [
    "OCTOP_EXTENSIONS_CONFIG_KEY",
    "OCTOP_EXTENSIONS_ENV",
    "current_extensions",
    "resolve_turn_extensions_env",
]
