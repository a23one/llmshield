"""List of functions-based matchers used to detect entities.

Description:
    This module contains utility functions used for entity validation and
    detection. Currently includes specialised validation algorithms such
    as the Luhn check for credit card validation, and reading the escaped
    characters of JSON text.

Functions:
    _luhn_check: Validates card numbers using the Luhn algorithm
    read_escapes: Reads the escaped characters within JSON text
    locate_escapes: Finds where something is in a text with such characters

Author:
    LLMShield by brainpolo, 2025-2026
"""

# Standard Library Imports
import re
from bisect import bisect_left
from collections.abc import Callable

# Local Imports
from .regex import ESCAPE_PATTERN


def _luhn_check(card_number: str) -> bool:
    """Validate card number using Luhn algorithm."""
    digits = [int(d) for d in card_number if d.isdigit()]
    checksum = digits.pop()
    digits.reverse()
    doubled = [(d * 2) if i % 2 == 0 else d for i, d in enumerate(digits)]
    total = sum(sum(divmod(d, 10)) for d in doubled) + checksum
    return total % 10 == 0


def _find_escape(match: re.Match[str]) -> int:
    r"""Find where an escaped character starts in a match of ESCAPE_PATTERN.

    The backslashes before it can include ordinary ones, each written as two.
    So "\\\u00e9" is a backslash and "é". In JSON text that is within JSON
    text, all of them are doubled again: "é" has 2, and a backslash has 4. In
    general, the lowest bit of their number is what belongs to the character.
    """
    count = len(match[1])
    return match.end(1) - (count & -count)


def read_escapes(text: str) -> str:
    r"""Read escaped characters, so that the words in JSON text can be found.

    For example, "Jos\u00e9" becomes "José". Line breaks, tabs and the like
    become quotes, which end a word and are never a part of an entity.

    Args:
        text: Any text, which can be JSON or have JSON within it

    Returns:
        The text with a single character for each escaped one

    """

    def read(match: re.Match[str]) -> str:
        """Read a single escaped character."""
        char = chr(int(match[2] or "0", 16))
        if char < " " or "\ud800" <= char <= "\udfff":
            char = '"'
        return text[match.start() : _find_escape(match)] + char

    return ESCAPE_PATTERN.sub(read, text) if "\\" in text else text


def locate_escapes(text: str) -> Callable[[int], int]:
    """Prepare to find where something is in a text with escaped characters.

    Args:
        text: Any text

    Returns:
        Function that converts a position in read_escapes(text) to the same
        position in the text itself

    """
    if "\\" not in text:
        return lambda position: position

    positions = []  # Of every escaped character that has been read
    shifts = [0]  # How much shorter the text is after each of them
    for match in ESCAPE_PATTERN.finditer(text):
        start = _find_escape(match)
        positions.append(start - shifts[-1])
        shifts.append(shifts[-1] + match.end() - start - 1)
    return lambda position: position + shifts[bisect_left(positions, position)]
