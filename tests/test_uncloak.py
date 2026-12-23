"""Test uncloaking functionality for restoring entities.

Description:
    This test module provides testing for the uncloaking functionality that
    restores original entities from cloaked placeholders in LLM responses,
    with focus on edge cases and error handling.

Test Classes:
    - TestUncloak: Tests uncloaking edge cases and validation

Author:
    LLMShield by brainpolo, 2025-2026
"""

import json
import unittest
from typing import NamedTuple

from parameterized import parameterized
from pydantic import BaseModel

from llmshield import LLMShield


class Person(BaseModel):
    """Model within a response."""

    name: str


class Contact(NamedTuple):
    """Value within a response."""

    name: str
    number: int


class TestUncloak(unittest.TestCase):
    """Tests for the uncloak functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.shield = LLMShield()

    def test_uncloak_empty_input_raises(self):
        """Test that empty input raises ValueError."""
        with self.assertRaises(ValueError):
            self.shield.uncloak("", {})

    def test_uncloak_partial_replacements(self):
        """Test uncloaking when entity map is incomplete."""
        result = self.shield.uncloak(
            "Hello [PERSON_0] and [PERSON_1]",
            {"[PERSON_0]": "John"},
        )
        self.assertEqual(result, "Hello John and [PERSON_1]")

    def test_uncloak_repeated_placeholder(self):
        """Test uncloaking with the same placeholder appearing twice."""
        result = self.shield.uncloak(
            "[PERSON_0] [PERSON_0] [PERSON_1]",
            {"[PERSON_0]": "John", "[PERSON_1]": "Smith"},
        )
        self.assertEqual(result, "John John Smith")

    @parameterized.expand(
        [
            ("list", ["<PERSON_0>"], ["Tom Ray"]),
            ("tuple", {"a": ("<PERSON_0>",)}, {"a": ("Tom Ray",)}),
            ("set", {"a": {"<PERSON_0>"}}, {"a": {"Tom Ray"}}),
            (
                "frozenset",
                {"a": frozenset(["<PERSON_0>"])},
                {"a": frozenset(["Tom Ray"])},
            ),
            (
                "namedtuple",
                {"a": Contact("<PERSON_0>", 1)},
                {"a": Contact("Tom Ray", 1)},
            ),
            (
                "model",
                {"a": [Person(name="<PERSON_0>")]},
                {"a": [Person(name="Tom Ray")]},
            ),
            (
                "keys",
                {"<PERSON_0>": {"<PERSON_0>": 1}, 2: None},
                {"Tom Ray": {"Tom Ray": 1}, 2: None},
            ),
        ]
    )
    def test_collections(self, _name, response, expected):
        """Test every collection is restored, and keeps its type."""
        entity_map = {"<PERSON_0>": "Tom Ray"}
        restored = self.shield.uncloak(response, entity_map)
        self.assertEqual(restored, expected)
        self.assertEqual(repr(restored), repr(expected))

    @parameterized.expand(
        [
            ("known", "<PERSON_0_FIRST>, <PERSON_0_LAST>", "Tom, Ray"),
            ("after_full", "<PERSON_1_FIRST>", "Ann"),
            ("html", "&lt;PERSON_2_LAST&gt;", "B&amp;B"),
            ("json", r"\u003cPERSON_0_LAST\u003e", "Ray"),
            ("unknown", "<PERSON_9_FIRST>", "<PERSON_9_FIRST>"),
            ("no_name", "<PERSON_3_FIRST>", "<PERSON_3_FIRST>"),
            ("written_by_user", "<PERSON_4_FIRST>", "<PERSON_4_FIRST>"),
            ("html_by_user", "&lt;PERSON_4&gt;", "&lt;PERSON_4&gt;"),
            ("json_by_user", r"\u003cPERSON_4\u003e", r"\u003cPERSON_4\u003e"),
        ]
    )
    def test_forms_the_llm_makes_up(self, _name, response, expected):
        """Test a form of a name that is not in the entity map."""
        entity_map = {
            "<PERSON_0>": "Tom Ray",
            "<PERSON_0_FIRST>": "Tom",
            "<PERSON_0_LAST>": "Ray",
            "<PERSON_1>": "Ann",
            "<PERSON_1_FULL>": "Ann Lee",
            "<PERSON_2>": "Al B&B",
            "<PERSON_3>": " ",
            "<PERSON_4>": "<PERSON_4>",
        }
        self.assertEqual(self.shield.uncloak(response, entity_map), expected)

    @parameterized.expand(
        [
            ("quote", 'Tom "T" Ray'),
            ("new_line", "Tom\nRay"),
            ("backslash", "ACME\\tom"),
            ("slash", "https://a.com/x"),
        ]
    )
    def test_json_stays_valid(self, _name, value):
        """Test a value with characters that JSON has to escape."""
        restored = self.shield.uncloak('{"a": "<X_0>"}', {"<X_0>": value})
        self.assertEqual(json.loads(restored), {"a": value})

    def test_recursive_dict_uncloaking(self):
        """Test recursive uncloaking of deeply nested structures."""
        nested_response = {
            "header": "Message from [PERSON_0]",
            "body": "Hello from [ORGANISATION_0]",
            "metadata": {
                "sender": {
                    "name": "[PERSON_0]",
                    "email": "[EMAIL_0]",
                    "company": "[ORGANISATION_0]",
                },
                "recipients": [
                    {"name": "[PERSON_1]", "contact": "[PHONE_0]"},
                    {"name": "[PERSON_2]", "contact": "[EMAIL_1]"},
                ],
                "confidential": True,
                "nested": {"deeply": {"secret": ("Address: [IP_ADDRESS_0]")}},
            },
        }

        entity_map = {
            "[PERSON_0]": "John Doe",
            "[PERSON_1]": "Jane Smith",
            "[PERSON_2]": "Bob Johnson",
            "[ORGANISATION_0]": "Acme Corp",
            "[EMAIL_0]": "john.doe@example.com",
            "[EMAIL_1]": "bob@example.com",
            "[PHONE_0]": "+1-555-123-4567",
            "[IP_ADDRESS_0]": "192.168.1.1",
        }

        uncloaked = self.shield.uncloak(nested_response, entity_map)

        # Top-level strings
        self.assertEqual(uncloaked["header"], "Message from John Doe")

        # Nested dicts
        sender = uncloaked["metadata"]["sender"]
        self.assertEqual(sender["name"], "John Doe")
        self.assertEqual(sender["email"], "john.doe@example.com")

        # Lists of dicts
        recipients = uncloaked["metadata"]["recipients"]
        self.assertEqual(recipients[0]["name"], "Jane Smith")
        self.assertEqual(recipients[0]["contact"], "+1-555-123-4567")

        # Deep nesting
        self.assertEqual(
            uncloaked["metadata"]["nested"]["deeply"]["secret"],
            "Address: 192.168.1.1",
        )

        # Non-string values preserved
        self.assertTrue(uncloaked["metadata"]["confidential"])


if __name__ == "__main__":
    unittest.main()
