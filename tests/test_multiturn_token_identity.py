"""Qwen3 decode/encode and multi-turn radix-key identity tests."""

from __future__ import annotations

from pathlib import Path
import unittest

from transformers import AutoTokenizer

from benchmark.bench_cache import (
    common_prefix_length,
    session_system_prompt,
    validate_committed_history_prefix,
)
from miniengine.engine import Engine


class MultiturnTokenIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        model_dir = Path(__file__).resolve().parents[1] / "models" / "Qwen3-0.6B"
        cls.tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
            trust_remote_code=True,
            local_files_only=True,
        )
        cls.engine = Engine.__new__(Engine)
        cls.engine.tokenizer = cls.tokenizer

    def test_visible_text_token_ids_round_trip_exactly(self) -> None:
        texts = [
            " leading  and   repeated spaces ",
            "line one\n\nline three\n```cpp\nint x = 1;\n```",
            "中文 English 混排，标点！",
            "emoji 🫠🚀 and café",
            "龘",
        ]
        for text in texts:
            with self.subTest(text=text):
                original = self.tokenizer.encode(text, add_special_tokens=False)
                decoded = self.tokenizer.decode(
                    original,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                self.assertEqual(
                    self.tokenizer.encode(decoded, add_special_tokens=False),
                    original,
                )

    def test_special_tokens_are_checked_outside_visible_round_trip(self) -> None:
        think_id = self.tokenizer.convert_tokens_to_ids("<think>")
        end_think_id = self.tokenizer.convert_tokens_to_ids("</think>")
        token_ids = [think_id, end_think_id]
        decoded = self.tokenizer.decode(
            token_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

        self.assertEqual(decoded, "<think></think>")
        self.assertEqual(
            self.tokenizer.encode(decoded, add_special_tokens=False),
            token_ids,
        )

    def test_next_turn_preserves_every_committed_qwen_token(self) -> None:
        first_messages = [
            {"role": "system", "content": session_system_prompt(0)},
            {"role": "user", "content": "Tell me a fun fact about the moon."},
        ]
        assistant_text = (
            "The Moon reflects sunlight.\n"
            "It is not self-luminous. 🫠"
        )
        output_ids = self.tokenizer.encode(
            assistant_text,
            add_special_tokens=False,
        )
        next_messages = first_messages + [
            {"role": "assistant", "content": assistant_text},
            {"role": "user", "content": "Roughly how big is it?"},
        ]

        previous_prompt_ids = self.engine.tokenize_messages(first_messages)
        next_prompt_ids = self.engine.tokenize_messages(next_messages)
        # Match the real serving state: the final sampled output token has not
        # yet been fed through decode and therefore is not committed into KV.
        previous_kv_seq_len = len(previous_prompt_ids) + len(output_ids) - 1

        validate_committed_history_prefix(
            previous_prompt_ids,
            output_ids,
            previous_kv_seq_len,
            next_prompt_ids,
        )
        expected = previous_prompt_ids + output_ids[:-1]
        self.assertEqual(
            common_prefix_length(expected, next_prompt_ids),
            len(expected),
        )
        # The synthetic M3 workload must expose at least one real 256-token
        # cache page on turn 1 with the installed FlashAttention constraint.
        self.assertGreaterEqual(len(previous_prompt_ids), 257)

    def test_qwen_template_cannot_rewrite_generated_assistant_text(self) -> None:
        first_messages = [
            {"role": "system", "content": session_system_prompt(0)},
            {"role": "user", "content": "Tell me a fun fact about the moon."},
        ]
        # Qwen3's stock template strips leading newlines and interprets a
        # literal closing think tag. Both are valid visible model output and
        # must remain byte/token exact when replayed as conversation history.
        assistant_text = "\n\nLiteral </think> text must stay unchanged."
        output_ids = self.tokenizer.encode(
            assistant_text,
            add_special_tokens=False,
        )
        next_messages = first_messages + [
            {"role": "assistant", "content": assistant_text},
            {"role": "user", "content": "Roughly how big is it?"},
        ]

        previous_prompt_ids = self.engine.tokenize_messages(first_messages)
        next_prompt_ids = self.engine.tokenize_messages(next_messages)
        expected = previous_prompt_ids + output_ids[:-1]

        self.assertEqual(
            common_prefix_length(expected, next_prompt_ids),
            len(expected),
        )


if __name__ == "__main__":
    unittest.main()
