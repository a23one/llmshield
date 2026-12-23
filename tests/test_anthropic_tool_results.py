"""Test Anthropic tool result handling in message validation and processing.

Description:
    This test module validates proper handling of Anthropic tool result
    messages that contain list-formatted content blocks, ensuring validation
    and caching work correctly.

Test Classes:
    - TestAnthropicToolResults: Tests for tool result message handling

Author: LLMShield by brainpolo, 2025-2026
"""

import unittest
from unittest.mock import Mock

from llmshield import LLMShield
from llmshield.error_handling import validate_prompt_input


class TestAnthropicToolResults(unittest.TestCase):
    """Test Anthropic tool result message handling."""

    def test_validate_messages_with_list_content(self):  # skipcq: PYL-R0201
        """Test validation accepts list content for tool results."""
        messages = [
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_123",
                        "content": "15°C, Partly cloudy",
                    }
                ],
            },
        ]

        # Should not raise ValidationError
        validate_prompt_input(messages=messages)

    def test_ask_with_tool_result_messages(self):
        """Test ask method handles tool result messages with list content."""
        # Mock LLM function
        mock_llm = Mock()
        mock_llm.return_value = "The weather is 15°C and partly cloudy."

        shield = LLMShield(llm_func=mock_llm)

        messages = [
            {"role": "user", "content": "What's the weather in London?"},
            {"role": "assistant", "content": "I'll check the weather."},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_123",
                        "content": "15°C, Partly cloudy in London",
                    }
                ],
            },
        ]

        shield.ask(messages=messages)

        # Verify the mock was called
        self.assertTrue(mock_llm.called)

        # Check that messages were properly processed
        call_args = mock_llm.call_args[1]
        self.assertIn("messages", call_args)
        processed_messages = call_args["messages"]

        # Tool result is cloaked, and London is the same place in both
        self.assertEqual(len(processed_messages), 3)
        self.assertEqual(
            processed_messages[0]["content"],
            "What's the weather in <PLACE_0>?",
        )
        self.assertEqual(
            processed_messages[2]["content"],
            [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_123",
                    "content": "15°C, Partly cloudy in <PLACE_0>",
                }
            ],
        )

    def test_ask_caching_with_tool_results(self):
        """Test that caching works correctly with tool result messages."""
        mock_llm = Mock()
        mock_llm.return_value = "Response"

        shield = LLMShield(llm_func=mock_llm)

        # First conversation with tool results
        messages1 = [
            {"role": "user", "content": "Check weather in London"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "123",
                        "content": "15°C",
                    }
                ],
            },
            {"role": "user", "content": "What about New York?"},
        ]

        shield.ask(messages=messages1)

        # Second conversation with same prefix should use cache
        messages2 = [
            {"role": "user", "content": "Check weather in London"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "123",
                        "content": "15°C",
                    }
                ],
            },
            {"role": "user", "content": "What about Paris?"},  # Different
        ]

        shield.ask(messages=messages2)

        # Both calls should have been made
        self.assertEqual(mock_llm.call_count, 2)


if __name__ == "__main__":
    unittest.main()
