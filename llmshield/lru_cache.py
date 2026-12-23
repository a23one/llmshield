"""LRU cache implementation for entity maps.

Description:
    This module provides a lightweight Least Recently Used (LRU) cache
    implementation used for remembering the entities detected in a message,
    so earlier messages are not scanned again on every conversation turn.

Classes:
    LRUCache: Generic LRU cache with configurable capacity

Author:
    LLMShield by brainpolo, 2025-2026
"""

# Standard Library Imports
from collections import OrderedDict
from contextlib import suppress


class LRUCache[K, V]:
    """A simple thread-safe LRU cache implementation using OrderedDict.

    It has no lock, as each step is atomic. A lock could be held forever in a
    process that is forked while another thread uses the cache.

    Based on: https://llego.dev/posts/implement-lru-cache-python/
    """

    def __init__(self, capacity: int) -> None:
        """Initialise the LRUCache with a specific capacity.

        Args:
            capacity: The maximum number of items cache can hold before
                eviction.

        """
        self.cache: OrderedDict[K, V] = OrderedDict()
        self.capacity = capacity

    def __reduce__(self) -> tuple[type, tuple[int]]:
        """Copy or pickle as an empty cache, without the values in it."""
        return type(self), (self.capacity,)

    def get(self, key: K) -> V | None:
        """Retrieve an item from the cache.

        Args:
            key (K): The key of the item to retrieve.

        Returns:
            V | None: The value associated with the key, or None if not found.

        """
        try:
            self.cache.move_to_end(key)
            return self.cache[key]
        except KeyError:  # It was not there, or another thread removed it
            return None

    def put(self, key: K, value: V) -> None:
        """Add an item to the cache.

        Args:
            key (K): The key of the item to add.
            value (V): The value of the item to add.

        """
        self.cache.pop(key, None)
        self.cache[key] = value
        with suppress(KeyError):  # Another thread can have removed the last
            while len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
