"""Test cloaking of chat messages of every shape.

Description:
    This test module checks that text is found and cloaked wherever it is in
    a message, and that everything else is passed on unchanged.

Test Classes:
    - TestCloakMessage: Tests content, content blocks and tool calls

Author: LLMShield by brainpolo, 2025-2026
"""

import copy
import json
import unittest
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from anthropic.types import TextBlock, ToolUseBlock
from parameterized import parameterized
from pydantic import RootModel

from llmshield.cloak_message import (
    cloak_content,
    cloak_message,
    cloak_values,
)
from llmshield.exceptions import ValidationError

NOW = datetime.now(UTC)
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;Tom"}}


def hide_tom(text: str) -> str:
    """Cloak a single name."""
    return text.replace("Tom", "<P>")


class TestCloakMessage(unittest.TestCase):
    """Test cloaking the text within messages."""

    @parameterized.expand(
        [
            ("text", "Hi Tom", "Hi <P>"),
            ("nothing", None, None),
            ("list_of_text", ["Hi Tom", "Bye"], ["Hi <P>", "Bye"]),
            (
                "text_beside_an_image",
                [{"type": "text", "text": "Is this Tom?"}, IMAGE],
                [{"type": "text", "text": "Is this <P>?"}, IMAGE],
            ),
            (
                "files",
                [
                    {"type": "url", "url": "https://x.com/Tom.png"},
                    {"type": "image", "data": "Tom", "alt": "Tom"},
                ],
                [
                    {"type": "url", "url": "https://x.com/Tom.png"},
                    {"type": "image", "data": "Tom", "alt": "<P>"},
                ],
            ),
            (
                "tool_result",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": "Tom",
                        "content": [{"type": "text", "text": "Tom, 42"}],
                    }
                ],
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": "Tom",
                        "content": [{"type": "text", "text": "<P>, 42"}],
                    }
                ],
            ),
            (
                "tool_use",
                [{"type": "tool_use", "input": {"to": ["Tom"], "n": 1}}],
                [{"type": "tool_use", "input": {"to": ["<P>"], "n": 1}}],
            ),
            (
                "document",
                [
                    {
                        "type": "document",
                        "title": "CV of Tom",
                        "source": {"type": "text", "data": "I am Tom"},
                    }
                ],
                [
                    {
                        "type": "document",
                        "title": "CV of <P>",
                        "source": {"type": "text", "data": "I am <P>"},
                    }
                ],
            ),
            (
                "document_of_blocks",
                [{"source": {"type": "content", "content": ["I am Tom"]}}],
                [{"source": {"type": "content", "content": ["I am <P>"]}}],
            ),
            (
                "cited_document",
                [{"document": {"id": "1", "data": {"title": "Tom"}}}],
                [{"document": {"id": "1", "data": {"title": "<P>"}}}],
            ),
            (
                "function_response",
                [{"function_response": {"name": "f", "response": ["Tom"]}}],
                [{"function_response": {"name": "f", "response": ["<P>"]}}],
            ),
            (
                "blocks_of_an_earlier_response",
                [
                    TextBlock(type="text", text="Hi Tom"),
                    ToolUseBlock(
                        type="tool_use", id="1", name="f", input={"to": "Tom"}
                    ),
                ],
                [
                    {"type": "text", "text": "Hi <P>"},
                    {
                        "type": "tool_use",
                        "id": "1",
                        "name": "f",
                        "input": {"to": "<P>"},
                    },
                ],
            ),
            (
                "result_of_code",
                [
                    {
                        "code_execution_result": {
                            "output": "Tom",
                            "outcome": "OK",
                        }
                    }
                ],
                [
                    {
                        "code_execution_result": {
                            "output": "<P>",
                            "outcome": "OK",
                        }
                    }
                ],
            ),
            (
                "field_that_is_not_known",
                [{"type": "new", "new_id": "Tom", "new": [{"text": "Tom"}]}],
                [{"type": "new", "new_id": "Tom", "new": [{"text": "<P>"}]}],
            ),
            (
                "signature_and_time",
                [{"thoughtSignature": "Tom", "at": NOW, "text": "Tom"}],
                [{"thoughtSignature": "Tom", "at": NOW, "text": "<P>"}],
            ),
            (
                "web_search_result",
                [
                    {
                        "type": "web_search_result",
                        "title": "Tom Hanks",
                        "encrypted_content": "x",
                    }
                ],
                [
                    {
                        "type": "web_search_result",
                        "title": "Tom Hanks",
                        "encrypted_content": "x",
                    }
                ],
            ),
            (
                "reasoning_without_signature",
                [{"type": "thinking", "thinking": "Tom", "signature": ""}],
                [{"type": "thinking", "thinking": "<P>", "signature": ""}],
            ),
            (
                "signed_reasoning",
                [{"type": "thinking", "thinking": "Tom", "signature": "x"}],
                [{"type": "thinking", "thinking": "Tom", "signature": "x"}],
            ),
        ]
    )
    def test_content(self, _name, content, expected):
        """Test only text is cloaked, and the original is not modified."""
        original = copy.deepcopy(content)
        message = {"role": "user", "content": content, "name": "Tom"}
        self.assertEqual(
            cloak_message(message, hide_tom),
            {"role": "user", "content": expected, "name": "Tom"},
        )
        self.assertEqual(content, original)

    def test_reasoning_beside_the_content(self):
        """Test every field of a message is cloaked, not only its content."""
        details = {"type": "reasoning.summary", "id": "Tom", "summary": "Tom"}
        self.assertEqual(
            cloak_message({"reasoning_details": [details]}, hide_tom),
            {"reasoning_details": [{**details, "summary": "<P>"}]},
        )

    def test_no_tool_calls(self):
        """Test the empty fields of an earlier response."""
        message = {"content": "Tom", "tool_calls": None, "refusal": None}
        self.assertEqual(
            cloak_message(message, hide_tom), {**message, "content": "<P>"}
        )

    def test_parsed_copies_are_not_sent(self):
        """Test the model that an SDK adds to its own message is left out."""
        message = {"content": '{"name": "Tom"}', "parsed": {"name": "Tom"}}
        self.assertEqual(
            cloak_message(message, hide_tom), {"content": '{"name": "<P>"}'}
        )

    @parameterized.expand(
        [
            ("text", "Hi Tom", "Hi <P>"),
            ("list", ["Tom", 1], ["<P>", 1]),
            ("dict", {"to": "Tom"}, {"to": "<P>"}),
            ("number", 5, 5),
            ("nothing", None, None),
        ]
    )
    def test_model_around_a_single_value(self, _name, value, expected):
        """Test a Pydantic model that does not become a dict."""
        model = RootModel(value)
        self.assertEqual(cloak_content([model], hide_tom), [expected])
        self.assertEqual(cloak_values({"a": model}, hide_tom), {"a": expected})

    def test_unknown_block_is_refused(self):
        """Test a block that cannot be cloaked is never sent as it is."""
        block = SimpleNamespace(text="Hi Tom")
        with self.assertRaisesRegex(ValidationError, "SimpleNamespace"):
            cloak_content([block], hide_tom)

    @parameterized.expand(
        [
            ("json", '{"to": "Tom", "n": 1}', '{"to": "<P>", "n": 1}'),
            ("nothing_to_hide", '{"to":"Ann"}', '{"to":"Ann"}'),
            ("not_json", "to Tom", "to <P>"),
            (
                "rest_stays_the_same",
                '{"a": 1.10, "a":1E400,\n "b" :0.12345678901234567890, '
                r'"c": "\u00e9\/\"Tom\""}',
                '{"a": 1.10, "a":1E400,\n "b" :0.12345678901234567890, '
                r'"c": "\u00e9\/\"<P>\""}',
            ),
            ("keys", {"Tom": 1, 2: "Tom"}, {"<P>": 1, 2: "<P>"}),
            (
                "any_collection",
                {"a": ("Tom",), "b": {"Tom"}, "c": frozenset(["Tom"])},
                {"a": ["<P>"], "b": ["<P>"], "c": ["<P>"]},
            ),
            (
                "model",
                {"a": TextBlock(type="text", text="Tom")},
                {"a": {"type": "text", "text": "<P>", "citations": None}},
            ),
            ("dict", {"to": {"name": "Tom"}}, {"to": {"name": "<P>"}}),
            ("other_object", {"n": timedelta(1)}, {"n": timedelta(1)}),
        ]
    )
    def test_tool_call_arguments(self, _name, arguments, expected):
        """Test tool calls given as dicts and as objects of an SDK."""
        function = {"name": "email", "arguments": arguments}
        tool_call = {"id": "1", "type": "function", "function": function}
        tool_call_object = SimpleNamespace(
            **{**tool_call, "function": SimpleNamespace(**function)}
        )
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [tool_call, tool_call_object],
        }
        cloaked = {
            **tool_call,
            "function": {"name": "email", "arguments": expected},
        }
        self.assertEqual(
            cloak_message(message, hide_tom)["tool_calls"], [cloaked, cloaked]
        )

    def test_arguments_stay_valid_json(self):
        """Test a match can never span the quotes between two values."""

        def hide_everything(text):
            """Cloak the whole text."""
            return "<P>"

        function = {"name": "f", "arguments": '{"a": "Tom", "b": ["Ann"]}'}
        message = {"content": None, "tool_calls": [{"function": function}]}
        (tool_call,) = cloak_message(message, hide_everything)["tool_calls"]
        self.assertEqual(
            json.loads(tool_call["function"]["arguments"]),
            {"<P>": ["<P>"]},
        )


if __name__ == "__main__":
    unittest.main()
