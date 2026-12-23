"""Test allowlist functionality for excluding terms from PII detection.

Author:
    LLMShield by brainpolo, 2025-2026
"""

import unittest
from unittest.mock import Mock

from parameterized import parameterized

from llmshield import LLMShield
from llmshield.exceptions import ValidationError


class TestAllowlist(unittest.TestCase):
    """Test allowlist at instance and per-call levels."""

    def test_instance_level_allowlist(self):
        """Test that allowlisted terms are not cloaked."""
        shield = LLMShield(allowlist=["John"])
        cloaked, entity_map = shield.cloak("Contact John at john@example.com")
        # "John" should pass through, email should be cloaked
        self.assertIn("John", cloaked)
        self.assertNotIn("john@example.com", cloaked)
        self.assertTrue(any("EMAIL" in k for k in entity_map))
        self.assertFalse(any(v == "John" for v in entity_map.values()))

    def test_per_call_allowlist_via_cloak(self):
        """Test per-call allowlist on cloak() method."""
        shield = LLMShield()
        cloaked, _ = shield.cloak(
            "Contact John at john@example.com",
            allowlist=["John"],
        )
        self.assertIn("John", cloaked)
        self.assertNotIn("john@example.com", cloaked)

    def test_per_call_allowlist_via_ask(self):
        """Test per-call allowlist on ask() method."""
        captured = []

        def capture(**kwargs):
            """Capture LLM call arguments."""
            captured.append(kwargs.get("messages", []))
            return "OK"

        shield = LLMShield(llm_func=capture)
        shield.ask(
            messages=[
                {
                    "role": "user",
                    "content": ("Contact John at john@example.com"),
                }
            ],
            allowlist=["John"],
        )
        sent_content = captured[0][0]["content"]
        self.assertIn("John", sent_content)
        self.assertNotIn("john@example.com", sent_content)

    def test_merged_allowlist(self):
        """Test instance + per-call allowlists are merged."""
        shield = LLMShield(allowlist=["John"])
        cloaked, _ = shield.cloak(
            "John and Sarah at john@example.com",
            allowlist=["Sarah"],
        )
        self.assertIn("John", cloaked)
        self.assertIn("Sarah", cloaked)
        self.assertNotIn("john@example.com", cloaked)

    def test_case_insensitive_matching(self):
        """Test allowlist matching is case-insensitive."""
        shield = LLMShield(allowlist=["john"])
        cloaked, entity_map = shield.cloak("Contact John about the project")
        self.assertIn("John", cloaked)
        self.assertFalse(any(v == "John" for v in entity_map.values()))

    def test_case_insensitive_uppercase(self):
        """Test allowlist with uppercase input."""
        shield = LLMShield(allowlist=["JOHN"])
        cloaked, _ = shield.cloak("Contact John about the project")
        self.assertIn("John", cloaked)

    def test_non_allowlisted_entities_still_cloaked(self):
        """Test that entities not in allowlist are still cloaked."""
        shield = LLMShield(allowlist=["John"])
        cloaked, entity_map = shield.cloak(
            "John and Sarah at sarah@example.com"
        )
        self.assertIn("John", cloaked)
        self.assertNotIn("sarah@example.com", cloaked)
        self.assertTrue(any("EMAIL" in k for k in entity_map))

    def test_chaining_preserves_allowlist(self):
        """Test that chaining methods preserve the allowlist."""
        shield = LLMShield(allowlist=["John"]).without_contacts()
        cloaked, _ = shield.cloak("John at john@example.com called 555-1234")
        # John allowlisted, contacts disabled — nothing should be cloaked
        # except possibly other entity types
        self.assertIn("John", cloaked)
        # Email and phone should pass through (contacts disabled)
        self.assertIn("john@example.com", cloaked)

    def test_empty_allowlist_no_effect(self):
        """Test that empty allowlist has no effect."""
        shield = LLMShield(allowlist=[])
        cloaked, _ = shield.cloak("Contact John at john@example.com")
        # Everything should be cloaked as normal
        self.assertNotIn("john@example.com", cloaked)

    def test_none_allowlist_no_effect(self):
        """Test that None allowlist has no effect."""
        shield = LLMShield(allowlist=None)
        cloaked, _ = shield.cloak("Contact John at john@example.com")
        self.assertNotIn("john@example.com", cloaked)

    def test_allowlist_with_email(self):
        """Test allowlisting an email address."""
        shield = LLMShield(allowlist=["info@company.com"])
        cloaked, _ = shield.cloak("Email info@company.com or john@example.com")
        self.assertIn("info@company.com", cloaked)
        self.assertNotIn("john@example.com", cloaked)

    def test_allowlist_preserved_in_cache_size_change(self):
        """Test with_cache_size preserves allowlist."""
        shield = LLMShield(allowlist=["John"]).with_cache_size(500)
        cloaked, _ = shield.cloak("Contact John about the project")
        self.assertIn("John", cloaked)

    def test_allowlist_in_factory_method(self):
        """Test allowlist works with factory classmethods."""
        shield = LLMShield.disable_locations(
            allowlist=["John"],
        )
        cloaked, _ = shield.cloak("John lives in London")
        self.assertIn("John", cloaked)
        # London should pass through (locations disabled)
        self.assertIn("London", cloaked)

    def test_per_call_allowlist_multi_turn(self):
        """Test per-call allowlist applies to all messages."""
        captured = []

        def capture(**kwargs):
            """Capture LLM call arguments."""
            captured.append(kwargs.get("messages", []))
            return "OK"

        shield = LLMShield(llm_func=capture)
        shield.ask(
            messages=[
                {
                    "role": "user",
                    "content": "My friend John called me.",
                },
                {
                    "role": "assistant",
                    "content": "Tell me more about John.",
                },
                {
                    "role": "user",
                    "content": "John likes pizza.",
                },
            ],
            allowlist=["John"],
        )
        # All messages should have "John" preserved
        for msg in captured[0]:
            if msg["content"]:
                self.assertIn("John", msg["content"])

    @parameterized.expand(
        [
            ("all_of_it", "Priya Sharma met Raj Patel.",
             "Priya Sharma met <PERSON_0>."),
            ("another_case", "PRIYA SHARMA met Raj Patel.",
             "PRIYA SHARMA met <PERSON_0>."),
            ("after_a_title", "Dr. Priya Sharma left.",
             "Dr. Priya Sharma left."),
            ("possessive", "Priya Sharma's car", "Priya Sharma's car"),
            ("only_a_part_of_it", "Priya left. Mr Sharma left.",
             "<PERSON_0> left. Mr <PERSON_1> left."),
            ("within_a_longer_name", "Priya Sharma Ltd paid.",
             "<ORGANISATION_0> paid."),
            ("overlap", "Priya Sharma-Patel left.", "<PERSON_0> left."),
            ("start_of_a_word", "Priya Sharmaji left.", "<PERSON_0> left."),
            ("end_in_an_email", "Ask priya sharma@x.com",
             "Ask priya <EMAIL_0>"),
            ("start_in_an_email", "Ask raj@priya.com sharma",
             "Ask <EMAIL_0> sharma"),
            ("one_after_another",
             "Raj Patel, Priya Sharma, New York, Raj Patel",
             "<PERSON_0>, Priya Sharma, New York, <PERSON_0>"),
            ("in_json", r'{"a": "Priya Sharma\n", "b": "Raj Patel"}',
             r'{"a": "Priya Sharma\n", "b": "<PERSON_0>"}'),
            ("place", "From New York to London", "From New York to <PLACE_0>"),
            ("unknown_words", "Try Zorbian Quill today",
             "Try Zorbian Quill today"),
        ]
    )  # fmt: skip
    def test_a_term_stays_whole(self, _name, text, expected):
        """Test no part of an allowlisted term is hidden, but others are."""
        allowlist = ["Priya Sharma", "new york", "Zorbian Quill"]
        shield = LLMShield(allowlist=allowlist)
        cloaked, entity_map = shield.cloak(text)
        self.assertEqual(cloaked, expected)
        self.assertEqual(shield.uncloak(cloaked, entity_map), text)

    def test_a_term_that_was_hidden_before(self):
        """Test a term stays whole with the entity map of earlier calls."""
        shield = LLMShield()
        _, entity_map = shield.cloak("Priya Sharma and Mr Sharma")
        for known in (entity_map, entity_map.copy()):
            cloaked, _ = shield.cloak(
                "Priya Sharma and Mr Sharma", known, ["Priya Sharma"]
            )
            self.assertEqual(cloaked, "Priya Sharma and Mr <PERSON_0_LAST>")

    @parameterized.expand([("text", "Priya"), ("number", [5])])
    def test_invalid_allowlist(self, _name, allowlist):
        """Test a text is refused, as every letter would be a term.

        It is refused before the LLM is called.
        """
        llm = Mock()
        shield = LLMShield(llm_func=llm)
        for function in (
            lambda: LLMShield(allowlist=allowlist),
            lambda: shield.cloak("Hi", allowlist=allowlist),
            lambda: shield.ask(prompt="Hi", allowlist=allowlist),
        ):
            with self.assertRaisesRegex(ValidationError, "Allowlist"):
                function()
        llm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
