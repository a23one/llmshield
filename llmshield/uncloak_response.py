"""Response uncloaking module.

Description:
    This module handles the restoration of original sensitive data in LLM
    responses by replacing placeholders with their original values. It walks
    through a response of any shape, so it needs no knowledge of where each
    provider puts its text, tool calls or structured output.

Classes:
    Restorer: Restores the placeholders of an entity map

Note:
    This module is intended for internal use only. Users should interact
    with the LLMShield class rather than calling these functions directly.

Author:
    LLMShield by brainpolo, 2025-2026

"""

# Standard Library Imports
import copy
import html
import json
import re
from functools import lru_cache
from typing import Any

# Local Imports
from .matchers.functions import read_escapes
from .name_forms import NameForm
from .utils import LABEL_PATTERN, UNCHANGED_TYPES, PydanticLike, is_signed

# The number in a placeholder. Delimiters can have digits too, as in "[1:".
NUMBER_PATTERN = re.compile(r"(?<=_)[0-9]+")

# Checks after the first letter of a placeholder without delimiters that it is
# a word of its own. In JSON, it can follow an escaped line break. Everything
# that this allows has to match LABEL_PATTERN too, so that it is known if the
# user wrote it.
WORD_START = r"(?:(?<!\w\w)|(?<=(?<!\\)\\[nrt]\w))"

# Characters that have to be escaped within a string in JSON text. A slash can
# already be, as in "https:\/\/example.com".
UNSAFE_IN_JSON_PATTERN = re.compile(r'["\x00-\x1f]|\\(?!\\*/)')


def _is_json(text: str) -> bool:
    """Check if a text is a JSON object or array."""
    if not text.lstrip().startswith(("{", "[")):
        return False
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return False
    return True


@lru_cache
def _prepare_shapes(
    shapes: frozenset[str],
) -> tuple[frozenset[str], re.Pattern[str]]:
    """Prepare to find placeholders of some shapes, such as "<PERSON_0>".

    Returns:
        The shapes with the other ways to write them, and a pattern for all of
        them with any number

    """
    variants = set(shapes)
    for shape in shapes:
        # As a model writes it in HTML, "&lt;PERSON_0&gt;", and as some
        # providers write it in JSON, "\u003cPERSON_0\u003e"
        variants.add(html.escape(shape))
        for less, greater in (
            (r"\u003c", r"\u003e"),
            (r"\u003C", r"\u003E"),
        ):
            variants.add(shape.replace("<", less).replace(">", greater))
    longest_first = sorted(variants, key=lambda x: (-len(x), x))
    alternatives = []
    for shape in longest_first:
        alternative = NUMBER_PATTERN.sub("[0-9]+", re.escape(shape))
        if LABEL_PATTERN.fullmatch(shape):
            alternative = rf"{shape[0]}{WORD_START}{alternative[1:]}(?!\w)"
        alternatives.append(alternative)
    return frozenset(variants), re.compile("|".join(alternatives) or "(?!)")


class Restorer:
    """Restores the placeholders of an entity map, wherever they are."""

    def __init__(self, entity_map: dict[str, str]) -> None:
        """Prepare to restore the placeholders of an entity map."""
        # Another thread can add to the map in the meantime
        self.values = entity_map.copy()
        # What cloak() finds is safe, but a map can come from elsewhere. The
        # spaces keep a backslash apart from the slash of the next value.
        self.is_safe_in_json = not UNSAFE_IN_JSON_PATTERN.search(
            " ".join(self.values.values())
        )

        # Some models leave out the delimiters, as in "PERSON_0"
        for placeholder, value in list(self.values.items()):
            label = LABEL_PATTERN.search(placeholder)
            if label and value != placeholder:  # Else the user wrote it
                self.values.setdefault(label[0], value)

        # Most placeholders only differ in their number, so one alternative
        # for each shape keeps the pattern short
        shapes = {NUMBER_PATTERN.sub("0", key) for key in self.values}
        self.shapes, self.pattern = _prepare_shapes(frozenset(shapes))

    def restore(self, value: Any, *, is_response_part: bool = False) -> Any:
        """Return a copy of a value with all text in it restored.

        Args:
            value: Text, or any nesting of lists, dicts, sets and Pydantic
                models
            is_response_part: Whether the value is a part of the response of
                an SDK, so that any object in it is restored too

        """
        if isinstance(value, (UNCHANGED_TYPES, type)) or is_signed(value):
            return value
        if isinstance(value, str):
            return self.restore_text(value)
        for kind in (list, tuple, set, frozenset):
            if isinstance(value, kind):
                items = [
                    self.restore(item, is_response_part=is_response_part)
                    for item in value
                ]
                return getattr(value, "_make", kind)(items)  # A namedtuple
        if isinstance(value, dict):
            return {
                self.restore(key): self.restore(item)
                for key, item in value.items()
            }
        if (is_response_part and hasattr(value, "__dict__")) or isinstance(
            value, PydanticLike
        ):
            return self._restore_object(value)
        return value

    def restore_text(self, text: str) -> str:
        """Restore text, which stays valid if it is JSON."""
        if self.is_safe_in_json or not _is_json(text):
            return self.substitute(text)
        return self.pattern.sub(
            lambda match: UNSAFE_IN_JSON_PATTERN.sub(
                lambda unsafe: json.dumps(unsafe[0])[1:-1],
                self._find_value(match[0]),
            ),
            text,
        )

    def substitute(
        self, text: str, start: int = 0, end: int | None = None
    ) -> str:
        """Restore plain text, and return the part between two positions.

        What is around it decides if "PERSON_0" is a word of its own.
        """
        end = len(text) if end is None else end
        pieces = []
        for match in self.pattern.finditer(text, start):
            if match.end() > end:
                break
            pieces += text[start : match.start()], self._find_value(match[0])
            start = match.end()
        return "".join(pieces) + text[start:end]

    def _find_value(self, written: str) -> str:
        """Return the value of a placeholder, or itself if it has none."""
        value = self._look_up(written)
        if value is not None:
            return value
        in_html = "&" in written
        placeholder = (
            html.unescape(written) if in_html else read_escapes(written)
        )
        value = self._look_up(placeholder)
        if value is None or value == placeholder:  # The user wrote it
            return written
        return html.escape(value, quote=False) if in_html else value

    def _look_up(self, placeholder: str) -> str | None:
        """Return the value of a placeholder, if it has one.

        A model that has seen <PERSON_0_FIRST> may also write
        <PERSON_1_FIRST>, which is then the first word of <PERSON_1>.
        """
        if placeholder in self.values:
            return self.values[placeholder]
        for form, index in ((NameForm.FIRST, 0), (NameForm.LAST, -1)):
            for known in (
                placeholder.replace(form, NameForm.FULL),
                placeholder.replace(f"_{form}", ""),
            ):
                name = self.values.get(known, known)
                if name != known and name.strip():
                    return name.split()[index]
        return None

    def _restore_object(self, value: Any) -> Any:
        """Restore the attributes of an object, such as a Pydantic model.

        They are set without validation, as a value can be longer than its
        placeholder and so exceed a limit that the placeholder did not.
        """
        if "_proto" in vars(value):
            return self._restore_xai_response(value)

        restored = copy.copy(value)
        # Pydantic keeps fields that a model does not define separately
        extra = getattr(restored, "__pydantic_extra__", None) or {}
        for fields in (vars(restored), extra):
            for name, item in fields.items():
                if not name.startswith("_"):
                    fields[name] = self.restore(item, is_response_part=True)
        return restored

    def _restore_xai_response(self, response: Any) -> Any:
        """Restore a response of the xAI SDK, which wraps a gRPC message."""
        restored = copy.deepcopy(response)
        for output in restored.proto.outputs:
            message = output.message
            message.content = self.restore_text(message.content)
            message.reasoning_content = self.restore_text(
                message.reasoning_content
            )
            for tool_call in message.tool_calls:
                function = tool_call.function
                function.arguments = self.restore_text(function.arguments)
        return restored


def _uncloak_response(response: Any, entity_map: dict[str, str]) -> Any:
    """Restore the original values in a response of any shape.

    ! Do not call this function directly, use `LLMShield.uncloak()` instead,
    ! which checks its arguments.

    Args:
        response: The LLM response containing placeholders, which is not
            modified
        entity_map: Mapping of placeholders to their original values

    Returns:
        Copy of the response, of the same type, with the values restored

    """
    if not entity_map:
        return response
    return Restorer(entity_map).restore(response, is_response_part=True)
