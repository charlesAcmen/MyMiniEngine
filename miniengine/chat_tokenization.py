"""Chat-template tokenization and user-visible text decoding.

This module isolates tokenizer-specific compatibility rules from Engine's
model execution and KV-cache lifecycle. In particular, Qwen3 rewrites some
historical assistant text inside its stock chat template; preserving those
already-committed token IDs is required for safe multi-turn prefix reuse.
"""

from __future__ import annotations

from typing import Any

from tokenizers.decoders import DecodeStream


class IncrementalDecoder:
    """Tokenizer-owned streaming decoder exposed as one narrow capability."""

    def __init__(self, backend_tokenizer: Any) -> None:
        self._backend_tokenizer = backend_tokenizer
        self._stream = DecodeStream([], skip_special_tokens=True)

    def step(self, token_id: int) -> str | None:
        return self._stream.step(self._backend_tokenizer, token_id)


def tokenize_chat_messages(
    tokenizer: Any,
    messages: list[dict[str, str]],
) -> list[int]:
    """Apply the chat template without rewriting committed assistant tokens."""
    disabled_thinking_prefix = "<think>\n\n</think>\n\n"
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    # Qwen3 models support enable_thinking; silently ignore if unsupported.
    try:
        # Qwen3's template strips leading newlines from historical assistant
        # content and interprets a literal closing think tag as a reasoning
        # delimiter. Both transformations can change tokens that were already
        # committed to KV. Render inert placeholders instead, then splice the
        # exact visible assistant text back afterwards.
        rendered_messages = [dict(message) for message in messages]
        assistant_contents: list[tuple[str, str]] = []
        all_content = "\n".join(
            str(message.get("content", "")) for message in messages
        )
        for index, message in enumerate(rendered_messages):
            if message.get("role") != "assistant":
                #skip user and system
                #Qwen3 chat template:delete leading newlines
                #identify <think>...</think> blocks and strip them
                #rewrite the assistant content when thinking closed
                continue
            placeholder = f"__MINIENGINE_ASSISTANT_CONTENT_{index}__"
            if placeholder in all_content:
                #rare
                raise ValueError(
                    "message content collides with assistant placeholder"
                )
            content = str(message.get("content", ""))
            #from {"role": "assistant", "content": "\n\n你好！"}
            #to {"role": "assistant", "content": "__MINIENGINE_ASSISTANT_CONTENT_1__"}
            message["content"] = placeholder
            assistant_contents.append((placeholder, content))
        text = tokenizer.apply_chat_template(
            rendered_messages,
            enable_thinking=False,
            **kwargs,
        )
        # Qwen3 adds the disabled-thinking prefix to the final generation
        # prompt but strips thinking blocks from historical assistants.
        # Restore the exact prefix after rendering so a later turn begins
        # with the tokens that were actually processed on the earlier turn.
        assistant_marker = "<|im_start|>assistant\n"
        search_start = 0
        text_cursor = 0
        token_ids: list[int] = []
        for placeholder, content in assistant_contents:
            needle = assistant_marker + placeholder
            position = text.find(needle, search_start)
            if position < 0:
                raise ValueError(
                    "Qwen3 chat template did not preserve assistant placeholder"
                )
            insert_at = position + len(assistant_marker)
            # Encode each historical assistant as its own token segment.
            # Re-encoding the fully concatenated string can let BPE merge
            # across the prompt/output boundary and mutate the last token
            # of the already-committed prompt.
            token_ids.extend(
                tokenizer.encode(
                    text[text_cursor:insert_at] + disabled_thinking_prefix,
                    add_special_tokens=False,
                )
            )
            token_ids.extend(
                tokenizer.encode(content, add_special_tokens=False)
            )
            text_cursor = insert_at + len(placeholder)
            search_start = text_cursor
        token_ids.extend(
            tokenizer.encode(text[text_cursor:], add_special_tokens=False)
        )
        return token_ids
    except TypeError:
        # M2 fallback retained for tokenizers without Qwen3's thinking option.
        # Such templates normally encode the literal assistant content without
        # adding Qwen's hidden thinking preamble.
        text = tokenizer.apply_chat_template(messages, **kwargs)
    return tokenizer.encode(text, add_special_tokens=False)


def decode_token_ids(tokenizer: Any, token_ids: list[int]) -> str:
    """Decode one complete generated sequence into user-visible text."""
    return tokenizer.decode(
        token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def create_incremental_decoder(tokenizer: Any) -> IncrementalDecoder:
    """Create request-local Unicode-safe decoding state for HTTP streaming."""
    return IncrementalDecoder(tokenizer.backend_tokenizer)

