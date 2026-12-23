"""Message cloaking module.

Description:
    This module cloaks the text within a chat message, whatever its shape. It
    covers plain text, lists of content blocks and tool calls. All text is
    cloaked, except for the few fields that a provider needs unchanged, such
    as ids. So a field that an SDK adds in the future is cloaked too.

Functions:
    to_dict: Convert a message or content block of an SDK to a dict
    cloak_message: Cloak the text of a message
    cloak_content: Cloak text or a list of content blocks
    cloak_values: Cloak the input or result of a tool

Note:
    This module is intended for internal use only. Users should interact
    with the LLMShield class rather than calling these functions directly.

Author:
    LLMShield by brainpolo, 2025-2026

"""

# Standard Library Imports
import json
import re
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from typing import Any

# Local Imports
from .exceptions import ValidationError
from .utils import UNCHANGED_TYPES, Message, PydanticLike, is_signed

type CloakText = Callable[[str], str]

JSON_STRING_PATTERN = re.compile(r'"((?:[^"\\]++|\\.)*+)"')

# Fields that a provider needs unchanged: ids, kinds of content, names of
# functions, and files. So are signatures, and those that end with "_id".
UNCHANGED_KEYS = frozenset(
    [
        "audio_url",
        "data",
        "encrypted_content",
        "encrypted_index",
        "encrypted_stdout",
        "file",
        "file_data",
        "file_url",
        "id",
        "image_url",
        "inline_data",
        "input_audio",
        "language",
        "media_type",
        "mime_type",
        "name",
        "outcome",
        "role",
        "server_name",
        "tool_name",
        "type",
        "video_url",
    ]
)

# Kinds of source that hold a file instead of text
FILE_TYPES = frozenset(["base64", "file", "url"])

# Fields that hold values chosen by the user, such as the input of a tool, in
# which any field can hold personal information
VALUE_KEYS = frozenset(
    ["args", "document", "documents", "input", "response", "tool_output"]
)

# Copies of other fields that an SDK adds to a response, and never sends
PARSED_KEYS = frozenset(["parsed", "parsed_arguments", "parsed_output"])


def to_dict(value: Any) -> Any:
    """Convert a message or content block of an SDK to a dict.

    Args:
        value: A Pydantic model from an earlier response, or anything else

    Returns:
        The fields that were set, or the value itself if it is not a model

    """
    if isinstance(value, PydanticLike):
        # The parsed output of an SDK does not have the type it declares
        return value.model_dump(exclude_unset=True, warnings=False)
    return value


def cloak_message(message: Message, cloak_text: CloakText) -> Message:
    """Cloak the content, tool calls, reasoning and other text of a message.

    Args:
        message: Message to cloak, which is not modified
        cloak_text: Function that cloaks a string

    Returns:
        Copy of the message with its text cloaked

    """
    return _cloak_block(message, cloak_text)


def cloak_content(content: Any, cloak_text: CloakText) -> Any:
    """Cloak text, a content block, or a list of them.

    Args:
        content: Text, a content block, a list of them, or None
        cloak_text: Function that cloaks a string

    Returns:
        The content with its text cloaked

    Raises:
        ValidationError: If there is an object that may hold text, but not in
            a way that is known

    """
    if isinstance(content, UNCHANGED_TYPES):
        return content
    if isinstance(content, str):
        return cloak_text(content)
    if isinstance(content, list | tuple):
        return [cloak_content(item, cloak_text) for item in content]
    if isinstance(content, dict):
        return _cloak_block(content, cloak_text)
    if isinstance(content, PydanticLike):
        return cloak_content(to_dict(content), cloak_text)
    raise ValidationError(
        "Content must consist of strings, dicts or Pydantic models to be "
        f"cloaked, but got: {type(content)}"
    )


def _cloak_block(block: dict, cloak_text: CloakText) -> dict:
    """Cloak a message, or a block such as a tool result or a document."""
    if block.get("type") in FILE_TYPES or is_signed(block):
        return block

    cloaked = {}
    for key, value in block.items():
        if key in PARSED_KEYS:
            continue
        if key == "data" and block.get("type") == "text":
            cloaked[key] = cloak_text(value)
        elif (
            key in UNCHANGED_KEYS
            or key.endswith("_id")
            or "signature" in key.lower()
        ):
            cloaked[key] = value
        elif key in VALUE_KEYS:
            cloaked[key] = cloak_values(value, cloak_text)
        elif key == "arguments":
            cloaked[key] = _cloak_arguments(value, cloak_text)
        elif key == "tool_calls" and value:
            cloaked[key] = [
                _cloak_block(_tool_call_to_dict(tool_call), cloak_text)
                for tool_call in value
            ]
        else:
            cloaked[key] = cloak_content(value, cloak_text)
    return cloaked


def _tool_call_to_dict(tool_call: Any) -> dict[str, Any]:
    """Convert a tool call of any SDK to a dict, even without Pydantic."""
    if isinstance(tool_call, dict | PydanticLike):
        return to_dict(tool_call)
    function = getattr(tool_call, "function", None)
    return {
        "id": getattr(tool_call, "id", None),
        "type": getattr(tool_call, "type", None),
        "function": function
        and {
            "name": getattr(function, "name", None),
            "arguments": getattr(function, "arguments", None),
        },
    }


def _cloak_arguments(arguments: Any, cloak_text: CloakText) -> Any:
    """Cloak tool call arguments, keeping JSON text valid.

    Cloaking the JSON as plain text could match across its quotes, so only
    the strings inside it are cloaked. The rest stays exactly as it was, such
    as a number with more digits than a float can hold.
    """
    if not isinstance(arguments, str):
        return cloak_values(arguments, cloak_text)
    try:
        json.loads(arguments)
    except (ValueError, RecursionError):
        return cloak_text(arguments)
    return JSON_STRING_PATTERN.sub(
        lambda match: f'"{cloak_text(match[1])}"', arguments
    )


def cloak_values(value: Any, cloak_text: CloakText) -> Any:
    """Cloak every string within a value that the user or a tool has chosen.

    Args:
        value: Text, or any nesting of lists, dicts, sets, dataclasses and
            Pydantic models. The keys of a dict are cloaked too, as in
            {"Priya Sharma": 3}.
        cloak_text: Function that cloaks a string

    Returns:
        The value as an SDK can send it, made up of lists and dicts

    """
    if isinstance(value, str):
        return cloak_text(value)
    if isinstance(value, UNCHANGED_TYPES):
        return value
    if isinstance(value, dict):
        return {
            cloak_text(key) if isinstance(key, str) else key: cloak_values(
                item, cloak_text
            )
            for key, item in value.items()
        }
    if isinstance(value, list | tuple | set | frozenset):
        return [cloak_values(item, cloak_text) for item in value]
    is_model = isinstance(value, PydanticLike)
    if is_model or is_dataclass(value):
        fields = value.model_dump() if is_model else asdict(value)
        return cloak_values(fields, cloak_text)
    return value
