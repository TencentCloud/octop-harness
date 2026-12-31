"""Built-in media generation provider adapters."""

from octop_harness.media.providers.dashscope import DashScopeMediaProvider
from octop_harness.media.providers.minimax import MiniMaxMediaProvider
from octop_harness.media.providers.openai_compat import OpenAICompatibleMediaProvider
from octop_harness.media.providers.tencent_tokenhub import TencentTokenHubMediaProvider
from octop_harness.media.providers.volcengine import VolcengineMediaProvider

__all__ = [
    "DashScopeMediaProvider",
    "MiniMaxMediaProvider",
    "OpenAICompatibleMediaProvider",
    "TencentTokenHubMediaProvider",
    "VolcengineMediaProvider",
]
