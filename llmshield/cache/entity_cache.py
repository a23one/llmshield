"""Entity dictionaries, shared by every entity detector.

Description:
    This module loads the dictionaries used in entity detection (cities,
    countries, organisations, first names, ordinary words). Each is loaded
    when it is first used, and kept from then on.

Classes:
    EntityDictionaryCache: The dictionaries, with lookups for each

Functions:
    get_entity_cache: Get the instance that is shared by all detectors

Author:
    LLMShield by brainpolo, 2025-2026
"""

# Standard Library Imports
from functools import cached_property

# Local Imports
from ..error_handling import safe_resource_load


def _load(filename: str) -> frozenset[str]:
    """Load the entries of a dictionary file in lower case.

    Args:
        filename: Name of the dictionary file to load

    Returns:
        Frozenset of lowercased, cleaned entries

    Raises:
        ResourceLoadError: If resource file cannot be loaded

    """
    entries = safe_resource_load(
        "llmshield.matchers.dicts",
        filename,
        f"Loading entity dictionary {filename}",
    )
    return frozenset(entry.lower() for entry in entries)


class EntityDictionaryCache:
    """Entity dictionaries, each loaded when first used.

    Use get_entity_cache() to share the loaded dictionaries. It is safe to do
    so between threads, as at worst two of them load the same file.
    """

    @cached_property
    def cities(self) -> frozenset[str]:
        """Names of cities, states and other places within countries."""
        return _load("cities.txt")

    @cached_property
    def countries(self) -> frozenset[str]:
        """Names of countries."""
        return _load("countries.txt")

    @cached_property
    def organisations(self) -> frozenset[str]:
        """Names of organisations."""
        return _load("organisations.txt")

    @cached_property
    def first_names(self) -> frozenset[str]:
        """First names of people."""
        return _load("first_names.txt")

    @cached_property
    def english_corpus(self) -> frozenset[str]:
        """Ordinary English words."""
        return _load("corpus/english.txt") | _load("corpus/scowl.txt")

    @cached_property
    def surnames(self) -> frozenset[str]:
        """Surnames that are ordinary English words, or two in one."""
        return _load("corpus/surnames.txt")

    def get_all_places(self) -> frozenset[str]:
        """Get combined cities and countries set."""
        return self.cities | self.countries

    def is_place(self, text_lower: str) -> bool:
        """Check if a text in lower case is a known place."""
        return text_lower in self.cities or text_lower in self.countries

    def is_organisation(self, text_lower: str) -> bool:
        """Check if a text in lower case is a known organisation."""
        return text_lower in self.organisations

    def is_first_name(self, text_lower: str) -> bool:
        """Check if a word in lower case is a known first name."""
        return text_lower in self.first_names

    def is_english_word(self, text_lower: str) -> bool:
        """Check if a word in lower case is an ordinary English word."""
        return text_lower in self.english_corpus

    def is_surname(self, text_lower: str) -> bool:
        """Check if an ordinary word in lower case is also a surname."""
        return text_lower in self.surnames

    def preload_all(self) -> None:
        """Load all dictionaries now, so that the first request is fast."""
        for name, attribute in vars(type(self)).items():
            if isinstance(attribute, cached_property):
                getattr(self, name)

    def get_memory_stats(self) -> dict[str, int]:
        """Get the number of entries of every dictionary loaded so far."""
        return {name: len(entries) for name, entries in vars(self).items()}


_shared = EntityDictionaryCache()


def get_entity_cache() -> EntityDictionaryCache:
    """Get the entity dictionaries shared by all detectors."""
    return _shared
