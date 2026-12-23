"""Entity caching system.

Description:
    This subpackage provides efficient caching mechanisms for entity
    dictionaries used in detection. They are loaded once and shared, to
    ensure resource efficiency and consistent performance across multiple
    LLMShield instances.

Classes:
    EntityDictionaryCache: Entity dictionaries, each loaded when first used

Author:
    LLMShield by brainpolo, 2025-2026
"""

from .entity_cache import EntityDictionaryCache

__all__ = ["EntityDictionaryCache"]
