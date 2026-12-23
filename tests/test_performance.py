"""Test that what was made fast stays fast, and changes no result.

Description:
    How long something takes depends on the computer and on what else it is
    doing. So most of these tests count something instead, which gives the
    same answer everywhere: the functions that are called for each number, the
    memory that each entity takes, or how often a text is searched. The others
    compare two ways to do the same, one right after the other.

Test Classes:
    - TestManyNumbers: Tests responses and tools with thousands of numbers
    - TestCacheMemory: Tests how much the cache of a shield can grow
    - TestSearches: Tests the searches for names and links in a text

Author:
    LLMShield by brainpolo, 2025-2026
"""

# Standard Library Imports
import gc
import re
import sys
import tracemalloc
import unittest
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import UUID

# Third-party Imports
from parameterized import parameterized

# Local Imports
from llmshield import LLMShield
from llmshield.cloak_message import cloak_content, cloak_values
from llmshield.cloak_prompt import TOKEN_BEFORE_LINK_PATTERN
from llmshield.entity_detector import URL_PATTERN, EntityDetector
from llmshield.matchers.regex import CAPITALISED_WORD_PATTERN, LETTER
from llmshield.uncloak_response import Restorer
from tests.helpers import make_capture_llm

NUMBERS = [i / 7 for i in range(1_000)]
RESTORER = Restorer({"<PERSON_0>": "Priya Sharma"})
PROSE = (
    "the quick brown fox jumps over the lazy dog and then it sleeps. " * 400
)


def count_calls(function: Callable[[], object], *names: str) -> int:
    """Count the calls of any function, or of those in C with some names."""
    count = 0

    def on_event(_frame, event, called):
        nonlocal count
        if event == "c_call":
            count += not names or called.__name__ in names
        elif event == "call":
            count += not names

    previous = sys.getprofile()
    sys.setprofile(on_event)
    try:
        function()
    finally:
        sys.setprofile(previous)
    return count


def measure_memory(shield: LLMShield, texts: list[str]) -> int:
    """Measure the memory that a shield still holds after cloaking texts."""
    shield.cloak("Priya Sharma, Acme Corp, London")  # Loads the dictionaries
    gc.collect()
    tracemalloc.start()
    try:
        for text in texts:
            shield.cloak(text)
        shield.cloak("nothing")  # The latest entity map is kept too
        gc.collect()
        return tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()


def to_letters(number: int) -> str:
    """Write a number with letters, so that it can be in a name."""
    return "".join("abcdefghij"[int(digit)] for digit in f"{number:04}")


class TestManyNumbers(unittest.TestCase):
    """Test numbers are passed on without any further checks."""

    @parameterized.expand(
        [
            ("dict", lambda: RESTORER.restore({"rows": NUMBERS})),
            (
                "response",
                lambda: RESTORER.restore(
                    SimpleNamespace(rows=NUMBERS), is_response_part=True
                ),
            ),
            ("tool_input", lambda: cloak_values({"rows": NUMBERS}, str)),
            ("content", lambda: cloak_content([{"rows": NUMBERS}], str)),
        ]
    )
    def test_calls_for_each_number(self, _name, function):
        """Test a number takes two or three calls. It was up to 26."""
        self.assertLess(count_calls(function) / len(NUMBERS), 4)

    def test_calls_for_each_token(self):
        """Test a response with the probability of every token.

        Each has text, a number and a list of numbers. It was 143 calls.
        """
        tokens = [
            SimpleNamespace(token="a", logprob=-0.1, bytes=[1, 2])
            for _ in range(1_000)
        ]
        calls = count_calls(
            lambda: RESTORER.restore(tokens, is_response_part=True)
        )
        self.assertLess(calls / len(tokens), 80)

    @parameterized.expand(
        [
            (type(value).__name__, value)
            for value in (
                1,
                True,
                0.1,
                None,
                b"<PERSON_0>",
                Decimal("1.10"),
                UUID(int=5),
                datetime.now(UTC),
                datetime.now(UTC).date(),
                Enum("Kind", {"NAME": "<PERSON_0>"}).NAME,
            )
        ]
    )
    def test_values_without_text(self, _name, value):
        """Test they stay the same object, next to text that is changed."""
        self.assertIs(cloak_content(value, str), value)
        self.assertIs(cloak_values([value], str)[0], value)

        response = SimpleNamespace(rows=[value, "<PERSON_0>"], one=value)
        restored = RESTORER.restore(response, is_response_part=True)
        self.assertIs(restored.rows[0], value)
        self.assertIs(restored.one, value)
        self.assertEqual(restored.rows[1], "Priya Sharma")


class TestCacheMemory(unittest.TestCase):
    """Test how much the cache of a shield can grow."""

    def test_memory_for_each_entity(self):
        """Test an entity takes about 135 bytes. It was 185."""
        texts = [
            ", ".join(f"Zorb{to_letters(i)} Quill" for i in range(n, n + 500))
            for n in range(0, 1_500, 500)
        ]
        shield = LLMShield()
        memory = measure_memory(shield, texts)
        cached = [*shield._cache.cache.values()]
        self.assertEqual([*map(len, cached)], [1_500 // 500, 500, 500, 500, 0])
        self.assertLess(memory / 1_500, 160)

    def test_memory_for_each_message(self):
        """Test a message without entities takes 155 bytes. It was 370."""
        texts = [f"message {i}" for i in range(1_000)]
        memory = measure_memory(LLMShield(), texts)
        self.assertLess(memory / len(texts), 250)

    def test_default_size(self):
        """Test a shield remembers the last 1,000 messages, and no more."""
        shield = LLMShield()
        for i in range(1_100):
            shield.cloak(f"message {i}")
        self.assertEqual(len(shield._cache.cache), 1_000)

        detect = Mock(wraps=shield._detector.detect_entities)
        with patch.object(shield._detector, "detect_entities", detect):
            shield.cloak("message 1099")
            detect.assert_not_called()
            shield.cloak("message 0")
            detect.assert_called_once_with("message 0")

    def test_forgotten_messages(self):
        """Test a conversation that does not fit in the cache at all."""
        messages = [
            {
                "role": "user",
                "content": f"{i}. Zorb{to_letters(i % 9)} Quill met Mark "
                f"Baker, and Zorb{to_letters(i % 5)} called a{i}@x.com",
            }
            for i in range(40)
        ]
        results = []
        for size in (1, 7, 1_000):
            llm_func, captured = make_capture_llm()
            shield = LLMShield(llm_func=llm_func, max_cache_size=size)
            for turns in (39, 40, 40):
                shield.ask(messages=messages[:turns])
            results.append(captured)
            self.assertLessEqual(len(shield._cache.cache), size)
        self.assertEqual(results[0], results[2])
        self.assertEqual(results[1], results[2])
        self.assertEqual(results[0][1][:39], results[0][0])
        self.assertNotIn("Quill", str(results[0]))


class TestSearches(unittest.TestCase):
    """Test the searches for names and links in a text."""

    @parameterized.expand(
        [
            (
                "capitalised_words",
                CAPITALISED_WORD_PATTERN,
                CAPITALISED_WORD_PATTERN.pattern.replace(
                    f"{LETTER[:-1]}a-z]", f"(?![a-z]){LETTER}", 1
                ),
                0.75,
            ),
            (
                "words_before_links",
                TOKEN_BEFORE_LINK_PATTERN,
                rf"{LETTER}+?(?=https?:|(?!{LETTER}))|\d+",
                0.95,
            ),
        ]
    )
    def test_quicker_than_a_simpler_pattern(self, _name, quick, simple, limit):
        """Test the way a pattern is written is still worth it."""
        self.assertNotEqual(quick.pattern, simple)
        times = [1.0, 1.0]
        for _ in range(20):
            for i, pattern in enumerate((quick, re.compile(simple))):
                started = perf_counter()
                deque(pattern.finditer(PROSE), maxlen=0)
                times[i] = min(times[i], perf_counter() - started)
        self.assertLess(times[0] / times[1], limit)

    def test_a_text_is_searched_once_for_links(self):
        """Test the links that were found are not looked for again."""
        pattern = Mock(wraps=URL_PATTERN)
        with patch("llmshield.entity_detector.URL_PATTERN", pattern):
            entities, rest = EntityDetector()._detect_locators(
                "See https://a.com/x and www.b.com"
            )
        self.assertEqual(
            {entity.value for entity in entities},
            {"https://a.com/x", "www.b.com"},
        )
        self.assertNotIn("a.com", rest)
        pattern.finditer.assert_called_once()

    def test_searches_for_each_name(self):
        """Test a name takes one search for how it is joined. It was three."""
        text = " and ".join(f"Zorb{to_letters(i)}" for i in range(1_000))
        detector = EntityDetector()
        searches = count_calls(
            lambda: detector._collect_proper_nouns(text), "fullmatch", "sub"
        )
        self.assertLess(searches / 1_000, 1.5)


if __name__ == "__main__":
    unittest.main()
