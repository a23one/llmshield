"""Test default provider for generic LLM functions.

Description:
    This test module validates the DefaultProvider class that handles
    generic LLM functions when no specific provider is detected, ensuring
    compatibility with any LLM API.

Test Classes:
    - TestDefaultProvider: Tests generic provider functionality

Author: LLMShield by brainpolo, 2025-2026
"""

import unittest
from unittest.mock import Mock

from parameterized import parameterized

from llmshield.providers.base import BaseLLMProvider
from llmshield.providers.default_provider import DefaultProvider

MESSAGES = [{"role": "user", "content": "Hi <PERSON_0>"}]


class TestDefaultProvider(unittest.TestCase):
    """Test default provider functionality."""

    def setUp(self):
        """Set up test fixtures."""
        # Mock generic function
        self.mock_func = Mock()
        self.mock_func.__name__ = "generic_llm_function"
        self.mock_func.__qualname__ = "some.module.generic_llm_function"
        self.mock_func.__module__ = "some.module"

    def test_init(self):
        """Test initialization."""
        provider = DefaultProvider(self.mock_func)
        self.assertEqual(provider.llm_func, self.mock_func)

    def test_prepare_single_message_params_default(self):
        """Test preparing single message parameters with default behavior."""
        provider = DefaultProvider(self.mock_func)

        cloaked_text = "Hello <PERSON_0>"
        input_param = "original_param"
        stream = True
        kwargs = {
            "original_param": "Original text",
            "model": "test-model",
            "temperature": 0.8,
        }

        prepared_params, actual_stream = (
            provider.prepare_single_message_params(
                cloaked_text, input_param, stream, **kwargs
            )
        )

        # Check that original parameter is removed
        self.assertNotIn("original_param", prepared_params)

        # Check that prompt is used as default parameter name
        self.assertEqual(prepared_params["prompt"], cloaked_text)

        # Check other parameters are preserved
        self.assertEqual(prepared_params["model"], "test-model")
        self.assertEqual(prepared_params["temperature"], 0.8)

        # Check streaming is enabled
        self.assertTrue(prepared_params["stream"])
        self.assertTrue(actual_stream)

    @parameterized.expand(
        [
            ("prompt", lambda prompt: 0, {"prompt": "Hi <PERSON_0>"}),
            ("message", lambda message: 0, {"message": "Hi <PERSON_0>"}),
            (
                "message_first",
                lambda prompt=None, message=None: 0,
                {"message": "Hi <PERSON_0>"},
            ),
            ("messages", lambda messages: 0, {"messages": MESSAGES}),
            (
                "stream",
                lambda prompt, stream: 0,
                {"prompt": "Hi <PERSON_0>", "stream": True},
            ),
            (
                "any_parameter",
                lambda **kwargs: 0,
                {"prompt": "Hi <PERSON_0>", "stream": True},
            ),
            (
                "no_signature",
                dict.update,
                {"prompt": "Hi <PERSON_0>", "stream": True},
            ),
        ]
    )
    def test_single_message_params_fit_the_function(
        self, _name, llm_func, expected
    ):
        """Test only parameters that the function has are passed."""
        params, stream = DefaultProvider(
            llm_func
        ).prepare_single_message_params(
            "Hi <PERSON_0>", "prompt", True, prompt="Hi John"
        )
        self.assertEqual(params, expected)
        self.assertTrue(stream)

    def test_local_variables_are_not_parameters(self):
        """Test a local variable called message is not taken for one."""

        def ask_llm(prompt):
            """Build a message from the prompt."""
            message = f"Q: {prompt}"
            return message

        params, _ = DefaultProvider(ask_llm).prepare_single_message_params(
            "Hi", "prompt", False
        )
        self.assertEqual(params, {"prompt": "Hi"})

    def test_prepare_multi_message_params(self):
        """Test preparing multi-message parameters."""
        provider = DefaultProvider(self.mock_func)

        cloaked_messages = [
            {"role": "user", "content": "Hello <PERSON_0>"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "How are you?"},
        ]
        stream = True
        kwargs = {"model": "test-model", "temperature": 0.7}

        prepared_params, actual_stream = provider.prepare_multi_message_params(
            cloaked_messages, stream, **kwargs
        )

        # Check messages are preserved
        self.assertEqual(prepared_params["messages"], cloaked_messages)

        # Check other parameters are preserved
        self.assertEqual(prepared_params["model"], "test-model")
        self.assertEqual(prepared_params["temperature"], 0.7)

        # Check streaming is enabled
        self.assertTrue(prepared_params["stream"])
        self.assertTrue(actual_stream)

    def test_prepare_multi_message_params_no_stream(self):
        """Test preparing multi-message parameters without streaming."""
        provider = DefaultProvider(self.mock_func)

        cloaked_messages = [{"role": "user", "content": "Hello"}]
        stream = False
        kwargs = {"model": "test-model"}

        prepared_params, actual_stream = provider.prepare_multi_message_params(
            cloaked_messages, stream, **kwargs
        )

        # Check streaming is disabled
        self.assertFalse(prepared_params["stream"])
        self.assertFalse(actual_stream)

    @parameterized.expand(
        [
            # (description, stream, additional_kwargs, expected_keys)
            (
                "basic_streaming",
                True,
                {"model": "gpt-4"},
                ["messages", "stream", "model"],
            ),
            (
                "no_streaming",
                False,
                {"model": "gpt-4"},
                ["messages", "stream", "model"],
            ),
            (
                "with_temperature",
                True,
                {"model": "gpt-4", "temperature": 0.8},
                ["messages", "stream", "model", "temperature"],
            ),
            (
                "many_params",
                False,
                {
                    "model": "gpt-4",
                    "temperature": 0.7,
                    "max_tokens": 100,
                    "top_p": 0.9,
                    "frequency_penalty": 0.1,
                },
                [
                    "messages",
                    "stream",
                    "model",
                    "temperature",
                    "max_tokens",
                    "top_p",
                    "frequency_penalty",
                ],
            ),
            ("minimal", True, {}, ["messages", "stream"]),
        ]
    )
    def test_multi_message_param_preparation_variations(
        self, description, stream, additional_kwargs, expected_keys
    ):
        """Test multi-message parameter preparation.

        Parameterized test for different configuration scenarios.
        """
        provider = DefaultProvider(self.mock_func)

        messages = [{"role": "user", "content": "hello"}]
        prepared_params, actual_stream = provider.prepare_multi_message_params(
            messages, stream, **additional_kwargs
        )

        # Check all expected keys are present
        for key in expected_keys:
            self.assertIn(key, prepared_params)

        # Check messages are preserved
        self.assertEqual(prepared_params["messages"], messages)
        # Check stream setting
        self.assertEqual(actual_stream, stream)
        self.assertEqual(prepared_params["stream"], stream)

    @parameterized.expand(
        [
            # (description, function_attributes, should_handle)
            (
                "normal_function",
                {"__name__": "func", "__qualname__": "module.func"},
                True,
            ),
            (
                "lambda_function",
                {"__name__": "<lambda>", "__qualname__": "<lambda>"},
                True,
            ),
            (
                "builtin_function",
                {"__name__": "print", "__qualname__": "builtins.print"},
                True,
            ),
            (
                "mock_object",
                {"__name__": "mock", "__qualname__": "mock"},
                True,
            ),
            ("none_object", {}, True),  # DefaultProvider handles anything
            ("string_object", {}, True),  # Even non-functions
        ]
    )
    def test_can_handle_various_objects(
        self, description, function_attributes, should_handle
    ):
        """Test can_handle method with various object types."""
        if function_attributes:
            mock_obj = Mock()
            for attr, value in function_attributes.items():
                setattr(mock_obj, attr, value)
        else:
            mock_obj = "not a function"  # Test with non-function object

        result = DefaultProvider.can_handle(mock_obj)
        self.assertEqual(result, should_handle)


class TestBaseLLMProviderDefaults(unittest.TestCase):
    """Test BaseLLMProvider default prepare method implementations."""

    def setUp(self):
        """Set up a minimal subclass that uses base defaults."""
        self.mock_func = Mock(return_value="response")
        self.mock_func.__name__ = "test_func"
        self.mock_func.__qualname__ = "test_func"
        self.mock_func.__module__ = "test"

        class MinimalProvider(BaseLLMProvider):
            """Minimal provider subclass using base defaults."""

            @classmethod
            def can_handle(cls, llm_func):
                """Return True for any LLM function."""
                return True

        self.provider = MinimalProvider(self.mock_func)

    def test_prepare_single_message_default(self):
        """Test base prepare_single_message_params creates messages."""
        params, stream = self.provider.prepare_single_message_params(
            "Hello", "prompt", True, prompt="original", model="t"
        )
        self.assertEqual(
            params["messages"],
            [{"role": "user", "content": "Hello"}],
        )
        self.assertTrue(params["stream"])
        self.assertNotIn("prompt", params)
        self.assertEqual(params["model"], "t")
        self.assertTrue(stream)

    def test_prepare_multi_message_default(self):
        """Test base prepare_multi_message_params passes through."""
        msgs = [{"role": "user", "content": "Hi"}]
        params, stream = self.provider.prepare_multi_message_params(
            msgs, False, model="t"
        )
        self.assertEqual(params["messages"], msgs)
        self.assertFalse(params["stream"])
        self.assertEqual(params["model"], "t")
        self.assertFalse(stream)


class TestBaseProviderExecuteMethods(unittest.TestCase):
    """Test execute methods inherited from BaseLLMProvider."""

    def setUp(self):
        """Set up test fixtures."""
        self.mock_func = Mock(return_value="llm response")
        self.mock_func.__name__ = "generic_llm_function"
        self.mock_func.__qualname__ = "module.generic_llm_function"
        self.mock_func.__module__ = "some.module"
        self.provider = DefaultProvider(self.mock_func)

    def test_execute_single_message(self):
        """Test execute_single_message prepares and calls."""
        response, actual_stream = self.provider.execute_single_message(
            "Hello <PERSON_0>",
            "prompt",
            True,
            prompt="original",
            model="test",
        )

        self.assertEqual(response, "llm response")
        self.assertTrue(actual_stream)
        self.mock_func.assert_called_once()

    def test_execute_multi_message(self):
        """Test execute_multi_message prepares and calls."""
        messages = [
            {"role": "user", "content": "Hello <PERSON_0>"},
        ]
        response, actual_stream = self.provider.execute_multi_message(
            messages,
            False,
            model="test",
        )

        self.assertEqual(response, "llm response")
        self.assertFalse(actual_stream)
        self.mock_func.assert_called_once()
        call_kwargs = self.mock_func.call_args[1]
        self.assertEqual(call_kwargs["messages"], messages)
        self.assertFalse(call_kwargs["stream"])


if __name__ == "__main__":
    unittest.main()
