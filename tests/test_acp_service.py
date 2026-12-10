"""Regression coverage for outgoing ACP prompts."""

from acp.schema import TextContentBlock

from octop_harness.acp.service import ACPService


def test_outgoing_text_prompt_uses_sdk_content_block() -> None:
    (block,) = ACPService._prompt_blocks_to_models([{"type": "text", "text": "hello"}])

    assert isinstance(block, TextContentBlock)
    assert block.type == "text"
    assert block.text == "hello"
