"""Test the dictionaries used in entity detection.

Description:
    This test module checks that dictionaries are loaded when first used,
    only once, and shared, and that files are read correctly.

Test Classes:
    - TestEntityDictionaryCache: Tests loading and lookups
    - TestLoadFile: Tests reading a dictionary file

Author:
    LLMShield by brainpolo, 2025-2026
"""

# Standard Library Imports
import unittest
from io import StringIO
from itertools import chain
from unittest.mock import patch

# Third Party Imports
from parameterized import parameterized

# Local Imports
from llmshield.cache.entity_cache import (
    EntityDictionaryCache,
    _load,
    get_entity_cache,
)
from llmshield.entity_detector import EntityDetector
from llmshield.exceptions import ResourceLoadError

FILES = {
    "cities.txt": ["London", "Paris"],
    "countries.txt": ["France"],
    "organisations.txt": ["Acme"],
    "first_names.txt": ["Priya"],
    "corpus/english.txt": ["hello"],
    "corpus/scowl.txt": ["optimises"],
    "corpus/surnames.txt": ["hello"],
}


class TestEntityDictionaryCache(unittest.TestCase):
    """Test loading and lookups with small dictionaries."""

    def setUp(self):
        """Replace the dictionary files."""
        patcher = patch(
            "llmshield.cache.entity_cache.safe_resource_load",
            side_effect=lambda _package, filename, _operation: FILES[filename],
        )
        self.load = patcher.start()
        self.addCleanup(patcher.stop)
        self.cache = EntityDictionaryCache()

    def test_dictionaries_are_loaded_once_when_used(self):
        """Test nothing is loaded early, or twice."""
        self.assertEqual(self.cache.get_memory_stats(), {})
        for _ in range(2):
            self.assertEqual(self.cache.cities, {"london", "paris"})
        self.load.assert_called_once()
        self.assertEqual(self.cache.get_memory_stats(), {"cities": 2})

    def test_preload_all(self):
        """Test every dictionary is loaded."""
        self.cache.preload_all()
        self.assertEqual(self.load.call_count, len(FILES))
        self.assertEqual(
            self.cache.get_memory_stats(),
            {
                "cities": 2,
                "countries": 1,
                "organisations": 1,
                "first_names": 1,
                "english_corpus": 2,
                "surnames": 1,
            },
        )

    @parameterized.expand(
        [
            ("is_place", ["london", "paris", "france"]),
            ("is_organisation", ["acme"]),
            ("is_first_name", ["priya"]),
            ("is_english_word", ["hello", "optimises"]),
            ("is_surname", ["hello"]),
        ]
    )
    def test_lookups(self, method, expected):
        """Test each lookup finds the entries of its own dictionaries."""
        words = [entry.lower() for entry in chain(*FILES.values())]
        words = [*dict.fromkeys(words), "London", ""]
        lookup = getattr(self.cache, method)
        self.assertEqual([word for word in words if lookup(word)], expected)

    def test_get_all_places(self):
        """Test cities and countries are combined."""
        self.assertEqual(
            self.cache.get_all_places(), {"london", "paris", "france"}
        )

    def test_dictionaries_are_shared(self):
        """Test all detectors use the same instance."""
        self.assertIs(EntityDetector().cache, get_entity_cache())
        self.assertIs(EntityDetector().cache, EntityDetector().cache)


class TestLoadFile(unittest.TestCase):
    """Test reading a dictionary file."""

    @patch("llmshield.error_handling.resources")
    def test_comments_and_empty_lines_are_skipped(self, mock_resources):
        """Test only entries are returned, in lower case."""
        opened = mock_resources.files.return_value.joinpath.return_value.open
        opened.return_value = StringIO("# Cities\nLondon\n\n  New York \n")
        self.assertEqual(_load("cities.txt"), {"london", "new york"})

    @parameterized.expand(
        [
            ("missing", FileNotFoundError(), "Resource not found"),
            (
                "not_utf8",
                UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid"),
                "invalid",
            ),
        ]
    )
    @patch("llmshield.error_handling.resources")
    def test_errors(self, _name, error, message, mock_resources):
        """Test errors name the file that could not be loaded."""
        opened = mock_resources.files.return_value.joinpath.return_value.open
        opened.side_effect = error
        with self.assertRaisesRegex(
            ResourceLoadError, f"cities.txt.*{message}|{message}.*cities.txt"
        ):
            _load("cities.txt")


if __name__ == "__main__":
    unittest.main()
