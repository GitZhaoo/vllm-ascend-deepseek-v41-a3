"""Regression tests for literal image markers in DeepSeek V4.1 chat text.

Run with the patched vLLM on PYTHONPATH. Set DSV41_TEST_TOKENIZER to the
local checkpoint for the token-ID regression (no model weights are loaded).
"""

import os

import pytest

pytest.importorskip("vllm")

from vllm.tokenizers.deepseek_v41 import DeepseekV41Tokenizer, _normalize_messages
from vllm.tokenizers.deepseek_v41_encoding import IMAGE_PLACEHOLDER, encode_messages

LITERAL = IMAGE_PLACEHOLDER[:1] + "\u200b" + IMAGE_PLACEHOLDER[1:]


@pytest.mark.parametrize("role", ["user", "tool", "system", "developer", "assistant"])
def test_literal_in_string_content(role):
    message = {"role": role, "content": f"log: {IMAGE_PLACEHOLDER}"}
    (normalized,) = _normalize_messages([message])
    assert normalized["content"] == f"log: {LITERAL}"
    assert normalized["_image_indices"] == []
    assert message["content"] == f"log: {IMAGE_PLACEHOLDER}"


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_literal_in_assistant_reasoning(field):
    (normalized,) = _normalize_messages([{"role": "assistant", field: IMAGE_PLACEHOLDER}])
    assert normalized["reasoning_content"] == LITERAL


@pytest.mark.parametrize("kind", ["text", "input_text", "output_text", "tool_reference"])
def test_literal_in_text_part(kind):
    value_key = "name" if kind == "tool_reference" else "text"
    (normalized,) = _normalize_messages([
        {"role": "user", "content": [{"type": kind, value_key: IMAGE_PLACEHOLDER}]}
    ])
    assert normalized["content"] == LITERAL
    assert normalized["_image_indices"] == []


def test_mixed_prompt_keeps_only_real_image_placeholders():
    messages = _normalize_messages([
        {"role": "user", "content": [
            {"type": "text", "text": IMAGE_PLACEHOLDER},
            {"type": "image_url", "image_url": {"url": "unused-1"}},
            {"type": "image_url", "image_url": {"url": "unused-2"}},
        ]},
    ])
    image_order = []
    prompt = encode_messages(messages, thinking_mode="chat", image_order=image_order)
    assert prompt.count(IMAGE_PLACEHOLDER) == 2
    assert LITERAL in prompt
    assert image_order == [0, 1]


def test_checkpoint_tool_log_replay_does_not_encode_an_image_token():
    checkpoint = os.getenv("DSV41_TEST_TOKENIZER")
    if not checkpoint:
        pytest.skip("set DSV41_TEST_TOKENIZER to the local checkpoint")
    tokenizer = DeepseekV41Tokenizer.from_pretrained(checkpoint)
    image_token_ids = tokenizer.encode(IMAGE_PLACEHOLDER, add_special_tokens=False)
    assert len(image_token_ids) == 1
    messages = [
        {"role": "user", "content": "Inspect the log."},
        {"role": "assistant", "tool_calls": [{
            "id": "call_test", "type": "function",
            "function": {"name": "inspect_log", "arguments": "{}"},
        }]},
        {"role": "tool", "tool_call_id": "call_test", "content": f"HTTP 400: {IMAGE_PLACEHOLDER}"},
    ]
    image_order = []
    token_ids = tokenizer.apply_chat_template(messages, thinking=False, image_order=image_order)
    assert image_token_ids[0] not in token_ids
    assert image_order == []

    messages[0]["content"] = [{"type": "image_url", "image_url": {"url": "unused"}}]
    token_ids = tokenizer.apply_chat_template(messages, thinking=False, image_order=image_order)
    assert token_ids.count(image_token_ids[0]) == 1
    assert image_order == [0]
