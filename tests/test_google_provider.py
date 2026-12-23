"""Tests for Google provider, response detection, and uncloaking.

Description:
    This test module validates the GoogleProvider class, Google
    response detection functions, and Google response uncloaking.

Author: LLMShield by brainpolo, 2025-2026
"""

import unittest
from unittest.mock import Mock

from google.genai.types import GenerateContentConfig
from parameterized import parameterized

from llmshield import LLMShield
from llmshield.detection_utils import is_google_response_like
from llmshield.providers.google_provider import GoogleProvider
from llmshield.uncloak_response import _uncloak_response

# Helper mock classes (plain classes to avoid Mock auto-attributes)


class MockPart:
    """Mock Google Part object."""

    def __init__(
        self,
        text=None,
        thought=False,
        function_call=None,
    ):
        """Initialise mock part."""
        self.text = text
        self.thought = thought
        self.function_call = function_call


class MockFunctionCall:
    """Mock Google function call."""

    def __init__(self, name, args):
        """Initialise mock function call."""
        self.name = name
        self.args = args


class MockContent:
    """Mock Google Content object."""

    def __init__(self, role="model", parts=None):
        """Initialise mock content."""
        self.role = role
        self.parts = parts or []


class MockCandidate:
    """Mock Google Candidate object."""

    def __init__(
        self,
        content=None,
        finish_reason="STOP",
    ):
        """Initialise mock candidate."""
        self.content = content
        self.finish_reason = finish_reason


class MockUsageMetadata:
    """Mock Google usage metadata."""

    def __init__(
        self,
        prompt_token_count=10,
        candidates_token_count=5,
    ):
        """Initialise mock usage metadata."""
        self.prompt_token_count = prompt_token_count
        self.candidates_token_count = candidates_token_count


class MockGoogleResponse:
    """Mock Google GenerateContentResponse."""

    def __init__(
        self,
        candidates=None,
        usage_metadata=None,
    ):
        """Initialise mock Google response."""
        self.candidates = candidates or []
        self.usage_metadata = usage_metadata or MockUsageMetadata()

    @property
    def text(self):
        """Return text from first candidate's parts."""
        if not self.candidates:
            return None
        parts = self.candidates[0].content.parts
        for part in parts:
            if part.text and not part.thought:
                return part.text
        return None


def _make_google_func():
    """Create a mock function that looks like google.genai."""
    func = Mock()
    func.__name__ = "generate_content"
    func.__qualname__ = "Models.generate_content"
    func.__module__ = "google.genai.models"
    return func


def _make_simple_response(text="Hello back"):
    """Create a simple mock Google response."""
    return MockGoogleResponse(
        candidates=[
            MockCandidate(
                content=MockContent(
                    role="model",
                    parts=[MockPart(text=text)],
                )
            )
        ]
    )


class TestGoogleProviderCanHandle(unittest.TestCase):
    """Test GoogleProvider.can_handle detection."""

    def test_google_genai_module(self):
        """Test detection via google.genai in module."""
        func = _make_google_func()
        self.assertTrue(GoogleProvider.can_handle(func))

    def test_google_genai_submodule(self):
        """Test detection via google.genai submodule."""
        func = Mock()
        func.__module__ = "google.genai._api_client"
        func.__qualname__ = "Models.generate_content"
        self.assertTrue(GoogleProvider.can_handle(func))

    def test_non_google_function(self):
        """Test non-Google function is rejected."""
        func = Mock()
        func.__module__ = "openai.chat"
        func.__qualname__ = "Chat.create"
        self.assertFalse(GoogleProvider.can_handle(func))


class TestGoogleProviderExecute(unittest.TestCase):
    """Test the requests that GoogleProvider makes."""

    def setUp(self):
        """Set up test fixtures."""
        self.llm_func = _make_google_func()
        self.provider = GoogleProvider(self.llm_func)

    def request(self, messages, **kwargs):
        """Return the arguments that generate_content is called with."""
        self.provider.execute_multi_message(messages, False, **kwargs)
        return self.llm_func.call_args.kwargs

    def test_single_message(self):
        """Test a prompt becomes a user message."""
        response, stream = self.provider.execute_single_message(
            "Hello <PERSON_0>", "prompt", False, prompt="Hello Tom", model="m"
        )
        self.assertEqual(response, self.llm_func.return_value)
        self.assertFalse(stream)
        self.llm_func.assert_called_once_with(
            model="m",
            contents=[
                {"role": "user", "parts": [{"text": "Hello <PERSON_0>"}]}
            ],
        )

    def test_conversation(self):
        """Test roles, the system instruction and other parameters."""
        request = self.request(
            [
                {"role": "system", "content": "Be helpful"},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": None},
            ],
            temperature=0.7,
            max_tokens=100,
        )
        self.assertEqual(
            request,
            {
                "contents": [
                    {"role": "user", "parts": [{"text": "Hello"}]},
                    {"role": "model", "parts": [{"text": "Hi"}]},
                    {"role": "user", "parts": [{"text": ""}]},
                ],
                "config": {
                    "system_instruction": "Be helpful",
                    "temperature": 0.7,
                    "max_output_tokens": 100,
                },
            },
        )

    def test_content_blocks(self):
        """Test text and other parts keep their places."""
        image = {"inline_data": {"mime_type": "image/png", "data": b"0"}}
        request = self.request(
            [
                {
                    "role": "user",
                    "content": ["a", {"type": "text", "text": "b"}, image],
                }
            ]
        )
        self.assertEqual(
            request["contents"][0]["parts"],
            [{"text": "a"}, {"text": "b"}, image],
        )

    @parameterized.expand(
        [
            ("json", '{"q": "x"}', {"q": "x"}),
            ("dict", {"q": "x"}, {"q": "x"}),
            ("invalid_json", "{", {"INVALID_JSON": "{"}),
        ]
    )
    def test_tool_call_and_result(self, _name, arguments, expected):
        """Test a tool result takes its name from the tool call."""
        function = {"name": "search", "arguments": arguments}
        request = self.request(
            [
                {
                    "role": "assistant",
                    "content": "Searching",
                    "tool_calls": [{"id": "1", "function": function}],
                },
                {"role": "tool", "tool_call_id": "1", "content": "found"},
            ]
        )
        call, result = (
            {"function_response": {"name": "search", "response": response}}
            for response in ({"call": expected}, {"result": "found"})
        )
        self.assertEqual(
            request["contents"],
            [
                {"role": "model", "parts": [{"text": "Searching"}, call]},
                {"role": "user", "parts": [result]},
            ],
        )

    def test_results_of_several_tools(self):
        """Test every result has the name of the tool it is from."""
        names = {"1": "search", "2": "send"}
        calls = [
            {"id": number, "function": {"name": name, "arguments": "{}"}}
            for number, name in names.items()
        ]
        results = [
            {"role": "tool", "tool_call_id": number, "content": number}
            for number in ("2", "1")
        ]
        named = {"role": "tool", "name": "other", "content": "3"}
        request = self.request(
            [{"role": "assistant", "tool_calls": calls}, *results, named]
        )
        self.assertEqual(
            [
                part["function_response"]
                for content in request["contents"][1:]
                for part in content["parts"]
            ],
            [
                {"name": "send", "response": {"result": "2"}},
                {"name": "search", "response": {"result": "1"}},
                {"name": "other", "response": {"result": "3"}},
            ],
        )

    def test_tools(self):
        """Test OpenAI-style tools are converted, and others kept."""
        function = {"name": "search", "parameters": {"type": "object"}}
        request = self.request(
            [{"role": "user", "content": "Hi"}],
            tools=[
                {"type": "function", "function": function},
                {"google_search": {}},
            ],
        )
        self.assertEqual(
            request["config"]["tools"],
            [
                {"google_search": {}},
                {"function_declarations": [{**function, "description": ""}]},
            ],
        )

    @parameterized.expand(
        [
            ("nothing", None, "From message"),
            ("text", "Given", ["Given", "From message"]),
            ("list", ["Given"], ["Given", "From message"]),
            (
                "content",
                {"parts": [{"text": "Given"}]},
                [{"text": "Given"}, "From message"],
            ),
        ]
    )
    def test_system_instructions_are_combined(self, _name, given, expected):
        """Test neither system instruction is dropped."""
        request = self.request(
            [{"role": "system", "content": "From message"}],
            system_instruction=given,
        )
        self.assertEqual(request["config"]["system_instruction"], expected)

    @parameterized.expand(
        [
            ("dict", dict, "system_instruction"),
            ("rest_api", dict, "systemInstruction"),
            ("sdk", GenerateContentConfig, "system_instruction"),
        ]
    )
    def test_config_is_cloaked_and_kept(self, _name, config_type, param):
        """Test the system instruction within a config is not leaked."""
        self.llm_func.return_value = "OK <PERSON_0>"
        response = LLMShield(llm_func=self.llm_func).ask(
            prompt="Hi",
            model="m",
            temperature=0.5,
            config=config_type(
                **{param: "You assist Priya Sharma."},
                temperature=0.1,
                top_k=40,
            ),
        )
        self.assertEqual(response, "OK Priya Sharma")
        self.assertEqual(
            self.llm_func.call_args.kwargs["config"],
            {
                "system_instruction": "You assist <PERSON_0>.",
                "temperature": 0.5,
                "top_k": 40,
            },
        )

    def test_streaming(self):
        """Test the separate stream function of the client is used."""
        models = Mock()
        self.llm_func.__self__ = models
        response, stream = self.provider.execute_single_message(
            "Hello", "prompt", True, model="m"
        )
        self.assertTrue(stream)
        self.assertEqual(response, models.generate_content_stream.return_value)
        self.llm_func.assert_not_called()

    def test_streaming_without_stream_function(self):
        """Test the response comes in one go without a stream function."""
        response, stream = self.provider.execute_single_message(
            "Hello", "prompt", True, model="m"
        )
        self.assertFalse(stream)
        self.assertEqual(response, self.llm_func.return_value)


class TestGoogleResponseDetection(unittest.TestCase):
    """Test Google response detection functions."""

    def test_google_response_detected(self):
        """Test Google response is detected correctly."""
        resp = _make_simple_response()
        self.assertTrue(is_google_response_like(resp))

    def test_chatcompletion_not_detected(self):
        """Test ChatCompletion is not detected as Google."""
        # Plain class to avoid Mock auto-attributes
        resp = type(
            "ChatCompletion",
            (),
            {
                "choices": [],
                "model": "gpt-4",
                "candidates": [],
                "usage_metadata": None,
            },
        )()
        self.assertFalse(is_google_response_like(resp))

    def test_anthropic_not_detected(self):
        """Test Anthropic response not detected as Google."""
        resp = type(
            "AnthropicMsg",
            (),
            {
                "content": "Hello",
                "model": "claude-3",
                "role": "assistant",
            },
        )()
        self.assertFalse(is_google_response_like(resp))

    def test_xai_not_detected(self):
        """Test xAI response not detected as Google."""
        resp = type(
            "XAIResp",
            (),
            {"content": "Hello", "usage": None},
        )()
        self.assertFalse(is_google_response_like(resp))

    def test_string_not_detected(self):
        """Test plain string not detected as Google."""
        self.assertFalse(is_google_response_like("hello"))


class TestGoogleResponseUncloaking(unittest.TestCase):
    """Test Google response uncloaking."""

    def test_uncloak_text_content(self):
        """Test text content is uncloaked."""
        resp = _make_simple_response("Hello <PERSON_0>")
        entity_map = {"<PERSON_0>": "John"}

        result = _uncloak_response(resp, entity_map)
        part = result.candidates[0].content.parts[0]
        self.assertEqual(part.text, "Hello John")

    def test_uncloak_function_call_args(self):
        """Test function call arguments are uncloaked."""
        fc = MockFunctionCall("send_email", {"to": "<EMAIL_0>"})
        part = MockPart(function_call=fc)
        candidate = MockCandidate(
            content=MockContent(role="model", parts=[part])
        )
        resp = MockGoogleResponse(candidates=[candidate])
        entity_map = {"<EMAIL_0>": "john@example.com"}

        result = _uncloak_response(resp, entity_map)
        result_fc = result.candidates[0].content.parts[0].function_call
        self.assertEqual(result_fc.args, {"to": "john@example.com"})

    def test_uncloak_preserves_original(self):
        """Test original response is not modified."""
        resp = _make_simple_response("Hello <PERSON_0>")
        entity_map = {"<PERSON_0>": "John"}

        _uncloak_response(resp, entity_map)
        original_text = resp.candidates[0].content.parts[0].text
        self.assertEqual(original_text, "Hello <PERSON_0>")

    def test_uncloak_none_text(self):
        """Test None text is handled gracefully."""
        part = MockPart(text=None)
        candidate = MockCandidate(
            content=MockContent(role="model", parts=[part])
        )
        resp = MockGoogleResponse(candidates=[candidate])
        entity_map = {"<PERSON_0>": "John"}

        result = _uncloak_response(resp, entity_map)
        result_text = result.candidates[0].content.parts[0].text
        self.assertIsNone(result_text)

    def test_uncloak_empty_candidates(self):
        """Test empty candidates list is handled."""
        resp = MockGoogleResponse(candidates=[])
        entity_map = {"<PERSON_0>": "John"}

        result = _uncloak_response(resp, entity_map)
        self.assertEqual(result.candidates, [])

    def test_uncloak_multiple_parts(self):
        """Test multiple parts are all uncloaked."""
        parts = [
            MockPart(text="Hello <PERSON_0>"),
            MockPart(text="From <PLACE_0>", thought=True),
        ]
        candidate = MockCandidate(
            content=MockContent(role="model", parts=parts)
        )
        resp = MockGoogleResponse(candidates=[candidate])
        entity_map = {
            "<PERSON_0>": "John",
            "<PLACE_0>": "London",
        }

        result = _uncloak_response(resp, entity_map)
        result_parts = result.candidates[0].content.parts
        self.assertEqual(result_parts[0].text, "Hello John")
        self.assertEqual(result_parts[1].text, "From London")


if __name__ == "__main__":
    unittest.main()
