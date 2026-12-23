"""Test utility functions and helper methods.

Description:
    Comprehensive tests for all utility functions including conversation
    hashing, entity wrapping, text processing, input validation, protocol
    definitions, and ask_helper functionality.

Author:
    LLMShield by brainpolo, 2025-2026
"""

import unittest

from parameterized import parameterized

from llmshield.entity_detector import EntityType
from llmshield.utils import (
    PydanticLike,
    is_valid_delimiter,
    is_valid_stream_response,
    wrap_entity,
)


class TestIsValidDelimiter(unittest.TestCase):
    """Test delimiter validation."""

    @parameterized.expand(
        [
            ("single_char", "<", True),
            ("double_char", ">>", True),
            ("triple_char", "|||", True),
            ("space", " ", True),
            ("empty_string", "", False),
            ("none", None, False),
            ("integer", 123, False),
            ("list", [], False),
        ]
    )
    def test_is_valid_delimiter(self, description, delimiter, expected):
        """Test delimiter validation with various inputs."""
        self.assertEqual(is_valid_delimiter(delimiter), expected)


class TestWrapEntity(unittest.TestCase):
    """Test entity wrapping with delimiters."""

    @parameterized.expand(
        [
            (
                "angle_brackets",
                EntityType.PERSON,
                0,
                "<",
                ">",
                "<PERSON_0>",
            ),
            (
                "square_brackets",
                EntityType.EMAIL,
                5,
                "[",
                "]",
                "[EMAIL_5]",
            ),
            (
                "double_braces",
                EntityType.ORGANISATION,
                1,
                "{{",
                "}}",
                "{{ORGANISATION_1}}",
            ),
            (
                "asterisks",
                EntityType.PLACE,
                10,
                "***",
                "***",
                "***PLACE_10***",
            ),
        ]
    )
    def test_wrap_entity(  # noqa: PLR0913, PLR0917
        self, description, entity_type, suffix, start, end, expected
    ):
        """Test entity wrapping with various delimiters."""
        self.assertEqual(
            wrap_entity(entity_type, suffix, start, end), expected
        )


class TestIsValidStreamResponse(unittest.TestCase):
    """Test stream response validation."""

    @parameterized.expand(
        [
            ("list", [1, 2, 3], True),
            ("tuple", (1, 2, 3), True),
            ("set", {1, 2, 3}, True),
            ("range", range(5), True),
            ("iterator", iter([1, 2, 3]), True),
            ("string", "string", False),
            ("bytes", b"bytes", False),
            ("bytearray", bytearray(b"bytearray"), False),
            ("dict", {"key": "value"}, False),
            ("integer", 123, False),
            ("none", None, False),
        ]
    )
    def test_is_valid_stream_response(self, description, obj, expected):
        """Test stream response validation with various types."""
        self.assertEqual(is_valid_stream_response(obj), expected)


class TestPydanticLikeProtocol(unittest.TestCase):
    """Test PydanticLike protocol runtime checking."""

    def test_valid_implementation(self):
        """Test that complete implementation satisfies protocol."""

        class ValidModel:
            """Minimal PydanticLike implementation."""

            def model_dump(self) -> dict:
                """Serialise to dict."""
                return {"test": "data"}

            @classmethod
            def model_validate(cls, data: dict):
                """Create from dict."""
                return cls()

        obj = ValidModel()
        self.assertIsInstance(obj, PydanticLike)
        self.assertEqual(obj.model_dump(), {"test": "data"})
        self.assertIsInstance(ValidModel.model_validate({}), ValidModel)

    @parameterized.expand(
        [
            ("complete_model", True, True, True),
            ("empty_model", False, False, False),
            ("missing_validate", True, False, False),
            ("missing_dump", False, True, False),
        ]
    )
    def test_protocol_matching(
        self, description, has_dump, has_validate, should_match
    ):
        """Test protocol matching with various implementations."""
        attrs = {}
        if has_dump:

            def model_dump(self) -> dict:
                """Serialise to dict."""
                return {}

            attrs["model_dump"] = model_dump
        if has_validate:

            @classmethod
            def model_validate(cls, data: dict):
                """Create from dict."""
                return cls()

            attrs["model_validate"] = model_validate

        Model = type("Model", (), attrs)
        result = isinstance(Model(), PydanticLike)
        self.assertEqual(result, should_match)


if __name__ == "__main__":
    unittest.main(verbosity=2)
