"""Utility functions and type definitions.

Description:
    This module provides common utility functions, type definitions, and
    helper protocols used throughout the LLMShield library. It includes
    validation functions, text processing utilities, and protocol
    definitions for type safety.

Protocols:
    PydanticLike: Protocol for Pydantic-compatible objects

Functions:
    is_valid_delimiter: Validate delimiter strings
    wrap_entity: Create placeholder strings for entities
    is_valid_stream_response: Check if response is streamable
    is_signed: Check if a content block is signed by the provider

Author:
    LLMShield by brainpolo, 2025-2026
"""

# Python imports
import re
from collections.abc import AsyncIterable, Iterable, Mapping
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Any, Protocol, runtime_checkable
from uuid import UUID

# Local imports
from llmshield.entity_detector import EntityType

MAX_DIGITS = 9  # Of the number in a placeholder

# Matches what is between the delimiters of a placeholder: type, number and
# ending. It is not a part of a longer name, such as "WORK_PHONE_1", but can
# follow a digit, as of a phone number that is hidden. This is checked after
# the first letter, as text without that letter is then skipped quickly.
LABEL_START = r"(?<![^\W\d]\w)"
LABEL_PATTERN = re.compile(
    rf"({'|'.join(k.name[0] + LABEL_START + k.name[1:] for k in EntityType)})"
    rf"_([0-9]{{1,{MAX_DIGITS}}})(?![0-9])(_[A-Z]+)?"
)

# Types of value that hold no text, so are neither cloaked nor restored. They
# are checked for first, as there can be thousands of numbers in a response. A
# datetime is also a date.
UNCHANGED_TYPES = (
    int, float, Decimal, bytes, date, UUID, Enum, type(None)
)  # fmt: skip

# Types of content block that a provider can sign or encrypt, and the field
# that shows it: reasoning, and the results of a web search
SIGNATURE_FIELDS = {
    "thinking": "signature",
    "reasoning.text": "signature",
    "web_search_result": "encrypted_content",
    "web_search_result_location": "encrypted_index",
}


@runtime_checkable
class PydanticLike(Protocol):  # pylint: disable=unnecessary-ellipsis
    """A protocol for types that behave like Pydantic models.

    This is to provide type-safety for the uncloak function, which can accept
    either a string, list, dict, or a Pydantic model for LLM responses which
    return structured outputs.

    NOTE: This is not essential for the library, but it is used to provide
    type-safety for the uncloak function.

    Pydantic models have the following methods:
    - model_dump() -> dict
    - model_validate(data: dict) -> Any
    """

    def model_dump(self) -> dict:  # pragma: no cover
        """Convert the model to a dictionary."""
        ...  # pylint: disable=unnecessary-ellipsis

    @classmethod
    def model_validate(cls, data: dict) -> Any:  # pragma: no cover
        """Create a model instance from a dictionary."""
        ...  # pylint: disable=unnecessary-ellipsis


def is_valid_delimiter(delimiter: str) -> bool:
    """Validate a delimiter based on the following rules.

    - Must be a string.
    - Must be at least 1 character long.

    Args:
        delimiter: The delimiter to validate.

    Returns:
        True if the delimiter is valid, False otherwise.

    """
    return isinstance(delimiter, str) and len(delimiter) > 0


def wrap_entity(
    entity_type: EntityType,
    suffix: int,
    start_delimiter: str,
    end_delimiter: str,
    form: str | None = None,
) -> str:
    """Wrap an entity in a start and end delimiter.

    The wrapper works as follows:
    - The value will be wrapped with START_DELIMETER and END_DELIMETER.
    - The suffix will be appended to the entity.
    - So will the form, for another name of the same entity.

    Args:
        entity_type: The entity to wrap.
        suffix: The suffix to append to the entity.
        start_delimiter: The start delimiter.
        end_delimiter: The end delimiter.
        form: How a name relates to the first one with this suffix, such as
            "FIRST" for a first name.

    Returns:
        The wrapped entity.

    """
    label = f"{entity_type.name}_{suffix}" + (f"_{form}" if form else "")
    return f"{start_delimiter}{label}{end_delimiter}"


def is_valid_stream_response(obj: object) -> bool:
    """Check if obj is an iterable suitable for streaming.

    Args:
        obj: The object to check.

    Returns:
        True if obj is a synchronous or asynchronous iterable suitable for
        streaming, False otherwise.

    """
    # Exclude string-like and mapping types, and models that yield their fields
    excluded_types = (str, bytes, bytearray, Mapping, PydanticLike)
    return isinstance(obj, Iterable | AsyncIterable) and not isinstance(
        obj, excluded_types
    )


def is_signed(block: Any) -> bool:
    """Check if a content block is signed or encrypted by the provider.

    It has to be sent back exactly as it was received, so its placeholders
    are neither restored nor cloaked. Without a signature, it is like any
    other text, as is the user's own data that happens to have such a type.

    Args:
        block: A content block, or anything else

    Returns:
        True if it is signed or encrypted, False otherwise

    """
    is_dict = isinstance(block, dict)
    kind = block.get("type") if is_dict else getattr(block, "type", None)
    if not isinstance(kind, str) or kind not in SIGNATURE_FIELDS:
        return False
    field = SIGNATURE_FIELDS[kind]
    return bool(block.get(field) if is_dict else getattr(block, field, None))


type Message = dict[str, Any]
