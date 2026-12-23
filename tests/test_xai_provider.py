"""Tests for xAI provider, response detection, and uncloaking.

Description:
    This test module validates the XAIProvider class, xAI response
    detection functions, and xAI response uncloaking.

Author: LLMShield by brainpolo, 2025-2026
"""

import unittest
from unittest.mock import Mock

from parameterized import parameterized
from xai_sdk import chat as xai_chat
from xai_sdk.chat import Response, chat_pb2

from llmshield.detection_utils import is_xai_response_like
from llmshield.providers.xai_provider import XAIProvider
from llmshield.uncloak_response import _uncloak_response


# Helper to create mock xAI responses without auto-attributes
class MockXAIResponse:
    """Mock xAI response with only xAI-specific attributes."""

    def __init__(
        self,
        content="",
        tool_calls=None,
        usage=None,
    ):
        """Initialise mock xAI response."""
        self.content = content
        self.tool_calls = tool_calls or []
        self.usage = usage or MockUsage()


class MockUsage:
    """Mock token usage."""

    def __init__(
        self,
        prompt_tokens=10,
        completion_tokens=5,
    ):
        """Initialise mock usage."""
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class MockToolCall:
    """Mock xAI tool call."""

    def __init__(self, tc_id, name, arguments):
        """Initialise mock tool call."""
        self.id = tc_id
        self.function = MockFunction(name, arguments)


class MockFunction:
    """Mock tool call function."""

    def __init__(self, name, arguments):
        """Initialise mock function."""
        self.name = name
        self.arguments = arguments


def _make_xai_func():
    """Create a mock function that looks like xai_sdk."""
    func = Mock()
    func.__name__ = "create"
    func.__qualname__ = "Chat.create"
    func.__module__ = "xai_sdk.chat"
    return func


class TestXAIProviderCanHandle(unittest.TestCase):
    """Test XAIProvider.can_handle detection."""

    def test_xai_module(self):
        """Test detection via xai_sdk in module."""
        func = _make_xai_func()
        self.assertTrue(XAIProvider.can_handle(func))

    def test_xai_qualname(self):
        """Test detection via xai_sdk in qualname."""
        func = Mock()
        func.__module__ = "some.module"
        func.__qualname__ = "xai_sdk.Client.chat.create"
        self.assertTrue(XAIProvider.can_handle(func))

    def test_non_xai_function(self):
        """Test non-xAI function is rejected."""
        func = Mock()
        func.__module__ = "openai.chat"
        func.__qualname__ = "Chat.create"
        self.assertFalse(XAIProvider.can_handle(func))


class TestXAIProviderExecute(unittest.TestCase):
    """Test the requests that XAIProvider makes."""

    def setUp(self):
        """Set up test fixtures."""
        self.llm_func = _make_xai_func()
        self.provider = XAIProvider(self.llm_func)

    def request(self, messages, **kwargs):
        """Return the arguments that chat.create is called with."""
        self.provider.execute_multi_message(messages, False, **kwargs)
        return self.llm_func.call_args.kwargs

    def test_single_message(self):
        """Test a prompt becomes a user message."""
        response, stream = self.provider.execute_single_message(
            "Hello <PERSON_0>", "prompt", False, prompt="Hello Tom", model="m"
        )
        self.assertEqual(
            response, self.llm_func.return_value.sample.return_value
        )
        self.assertFalse(stream)
        self.llm_func.assert_called_once_with(
            model="m", messages=[xai_chat.user("Hello <PERSON_0>")]
        )

    def test_streaming(self):
        """Test the stream of the chat object is used."""
        response, stream = self.provider.execute_single_message(
            "Hello", "prompt", True, model="m"
        )
        self.assertTrue(stream)
        self.assertEqual(
            response, self.llm_func.return_value.stream.return_value
        )

    def test_conversation(self):
        """Test messages are converted to the types of the SDK."""
        function = {"name": "search", "arguments": '{"q": "x"}'}
        request = self.request(
            [
                {"role": "system", "content": "Be helpful"},
                {"role": "user", "content": ["a", {"text": "b"}]},
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": None},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "1", "function": function}],
                },
                {"role": "tool", "tool_call_id": "1", "content": "found"},
            ]
        )
        self.assertEqual(
            request["messages"],
            [
                xai_chat.system("Be helpful"),
                xai_chat.user("a", "b"),
                xai_chat.assistant("Hi"),
                xai_chat.user(""),
                chat_pb2.Message(
                    role="ROLE_ASSISTANT",
                    tool_calls=[{"id": "1", "function": function}],
                ),
                xai_chat.tool_result("found", tool_call_id="1"),
            ],
        )

    def test_tool_call_arguments_as_dict(self):
        """Test arguments given as a dict are converted to JSON."""
        function = {"name": "search", "arguments": {"q": "x"}}
        request = self.request(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "1", "function": function}],
                }
            ]
        )
        (tool_call,) = request["messages"][0].tool_calls
        self.assertEqual(tool_call.function.arguments, '{"q": "x"}')

    @parameterized.expand(["max_tokens", "max_completion_tokens"])
    def test_token_limit_is_kept(self, name):
        """Test the token limit is passed on, under the name xAI uses."""
        request = self.request([], temperature=0.5, **{name: 100})
        self.assertEqual(
            request, {"messages": [], "temperature": 0.5, "max_tokens": 100}
        )

    def test_tools(self):
        """Test OpenAI-style tools are converted, and others kept."""
        function = {"name": "search", "parameters": {"type": "object"}}
        request = self.request(
            [], tools=[{"type": "function", "function": function}, "other"]
        )
        self.assertEqual(
            request["tools"],
            [
                {
                    "function": {
                        "name": "search",
                        "parameters": '{"type": "object"}',
                    }
                },
                "other",
            ],
        )


class TestXAIResponseDetection(unittest.TestCase):
    """Test xAI response detection functions."""

    def test_xai_response_detected(self):
        """Test xAI response is detected correctly."""
        resp = MockXAIResponse(content="Hello")
        self.assertTrue(is_xai_response_like(resp))

    def test_chatcompletion_not_detected_as_xai(self):
        """Test ChatCompletion is not detected as xAI."""
        resp = Mock()
        resp.choices = []
        resp.model = "gpt-4"
        resp.content = "Hello"
        resp.usage = Mock()
        self.assertFalse(is_xai_response_like(resp))

    def test_anthropic_not_detected_as_xai(self):
        """Test Anthropic response is not detected as xAI."""
        resp = Mock()
        resp.content = "Hello"
        resp.model = "claude-3"
        resp.role = "assistant"
        resp.usage = Mock()
        self.assertFalse(is_xai_response_like(resp))

    def test_string_not_detected_as_xai(self):
        """Test plain string is not detected as xAI."""
        self.assertFalse(is_xai_response_like("hello"))


class TestXAIResponseUncloaking(unittest.TestCase):
    """Test xAI response uncloaking."""

    def test_uncloak_sdk_response(self):
        """Test a response of the SDK, whose attributes are read-only."""
        output = chat_pb2.CompletionOutput(
            message={
                "role": "ROLE_ASSISTANT",
                "content": "Hi <PERSON_0>",
                "reasoning_content": "This is <PERSON_0>",
            }
        )
        output.message.tool_calls.add(
            function={"name": "f", "arguments": '{"to": "<PERSON_0>"}'}
        )
        cloaked = Response(
            chat_pb2.GetChatCompletionResponse(outputs=[output]), 0
        )
        result = _uncloak_response(cloaked, {"<PERSON_0>": "John"})

        self.assertIsInstance(result, Response)
        self.assertEqual(result.content, "Hi John")
        self.assertEqual(result.reasoning_content, "This is John")
        self.assertEqual(
            result.tool_calls[0].function.arguments, '{"to": "John"}'
        )
        self.assertEqual(
            cloaked.tool_calls[0].function.arguments, '{"to": "<PERSON_0>"}'
        )

    def test_uncloak_content(self):
        """Test content is uncloaked."""
        resp = MockXAIResponse(content="Hello <PERSON_0>")
        entity_map = {"<PERSON_0>": "John"}

        result = _uncloak_response(resp, entity_map)
        self.assertEqual(result.content, "Hello John")

    def test_uncloak_tool_calls(self):
        """Test tool call arguments are uncloaked."""
        tc = MockToolCall(
            "call_1",
            "send_email",
            '{"to": "<EMAIL_0>"}',
        )
        resp = MockXAIResponse(
            content="Sending email",
            tool_calls=[tc],
        )
        entity_map = {"<EMAIL_0>": "john@example.com"}

        result = _uncloak_response(resp, entity_map)
        self.assertEqual(
            result.tool_calls[0].function.arguments,
            '{"to": "john@example.com"}',
        )

    def test_uncloak_preserves_original(self):
        """Test original response is not modified."""
        resp = MockXAIResponse(content="Hello <PERSON_0>")
        entity_map = {"<PERSON_0>": "John"}

        _uncloak_response(resp, entity_map)
        self.assertEqual(resp.content, "Hello <PERSON_0>")

    def test_uncloak_none_content(self):
        """Test None content is handled gracefully."""
        resp = MockXAIResponse(content=None)
        entity_map = {"<PERSON_0>": "John"}

        result = _uncloak_response(resp, entity_map)
        self.assertIsNone(result.content)

    def test_uncloak_empty_tool_calls(self):
        """Test empty tool calls list is handled."""
        resp = MockXAIResponse(
            content="Hello <PERSON_0>",
            tool_calls=[],
        )
        entity_map = {"<PERSON_0>": "John"}

        result = _uncloak_response(resp, entity_map)
        self.assertEqual(result.content, "Hello John")
        self.assertEqual(result.tool_calls, [])


if __name__ == "__main__":
    unittest.main()
