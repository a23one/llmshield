"""Streaming response uncloaking module.

Description:
    This module handles the restoration of original sensitive data in
    streaming LLM responses. Text is passed on as soon as it arrives, and only
    held back while it could be the beginning of a placeholder.

Functions:
    uncloak_stream_response: Restore entities in a streaming LLM response
    uncloak_async_stream_response: The same, for asynchronous streams
    get_chunk_text: Get the text of a chunk from any supported provider

Note:
    This module is intended for internal use only. Users should interact
    with the LLMShield class rather than calling these functions directly.

Author:
    LLMShield by brainpolo, 2025-2026

"""

# Standard Library Imports
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    Generator,
    Iterable,
)
from functools import lru_cache
from inspect import isawaitable
from typing import Any

# Local Imports
from .uncloak_response import NUMBER_PATTERN, Restorer
from .utils import MAX_DIGITS

CONTEXT = 3  # Characters that decide if a word starts, as after "\\n"


@lru_cache
def _find_beginnings(shapes: frozenset[str]) -> tuple[frozenset[str], int]:
    """List how placeholders of some shapes can begin, and their length.

    Which number a placeholder has makes no difference. Without an end
    delimiter, "PERSON_1" can be the beginning of "PERSON_12".
    """
    beginnings = frozenset(
        shape[:i]
        for shape in shapes
        for i in range(1, len(shape) + shape[-1:].isalnum())
    )
    return beginnings, max(map(len, shapes), default=0) + MAX_DIGITS


class _StreamUncloaker:
    """Restores placeholders in text that arrives in pieces."""

    def __init__(self, entity_map: dict[str, str]) -> None:
        """Prepare to restore the placeholders of an entity map."""
        self.entity_map = entity_map
        self.last = ""  # Characters that were passed on just before
        self.held = ""  # Text that may be the beginning of a placeholder
        self._prepare()

    def _prepare(self) -> None:
        """Prepare for the placeholders that are in the entity map now."""
        self.size = len(self.entity_map)
        self.restorer = Restorer(self.entity_map)
        self.beginnings, self.longest = _find_beginnings(self.restorer.shapes)

    def feed(self, text: str) -> str:
        """Add text and return everything that is ready to be shown."""
        if len(self.entity_map) != self.size:
            # A function that the SDK called has returned new personal data
            self._prepare()
        start = len(self.last)
        text = self.last + self.held + text
        ready_end = self._find_unfinished(text, start)
        self.held = text[ready_end:]
        self.last = text[:ready_end][-CONTEXT:]
        return self.restorer.substitute(text, start, ready_end)

    def finish(self) -> str:
        """Return the text that was still held back."""
        return self.restorer.substitute(self.last + self.held, len(self.last))

    def _find_unfinished(self, text: str, start: int) -> int:
        """Find where a placeholder begins that the text does not finish."""
        spans = [
            match.span()
            for match in self.restorer.pattern.finditer(text, start)
        ]
        for i in range(max(start, len(text) - self.longest), len(text)):
            if (
                text[i] in self.beginnings
                and NUMBER_PATTERN.sub("0", text[i:]) in self.beginnings
                and not any(first < i < end for first, end in spans)
            ):
                return i
        return len(text)


def uncloak_stream_response(
    stream: Iterable[Any], entity_map: dict[str, str]
) -> Generator[str, None, None]:
    """Uncloak a stream by replacing placeholders with values.

    The stream is closed at the end, and when this generator is closed early,
    so that the provider stops writing an answer that nobody reads.

    Args:
        stream: The stream of cloaked chunks.
        entity_map: A mapping of placeholders to original values.

    Yields:
        str: The uncloaked text, without empty chunks.

    """
    uncloaker = _StreamUncloaker(entity_map)
    try:
        for chunk in stream:
            if text := uncloaker.feed(get_chunk_text(chunk)):
                yield text
        if text := uncloaker.finish():
            yield text
    finally:
        if close := getattr(stream, "close", None):
            close()


async def uncloak_async_stream_response(
    stream: AsyncIterable[Any], entity_map: dict[str, str]
) -> AsyncGenerator[str, None]:
    """Uncloak an asynchronous stream, as uncloak_stream_response does.

    Args:
        stream: The asynchronous stream of cloaked chunks.
        entity_map: A mapping of placeholders to original values.

    Yields:
        str: The uncloaked text, without empty chunks.

    """
    uncloaker = _StreamUncloaker(entity_map)
    try:
        async for chunk in stream:
            if text := uncloaker.feed(get_chunk_text(chunk)):
                yield text
        if text := uncloaker.finish():
            yield text
    finally:
        # Generators have aclose(), and the streams of an SDK have close()
        close = getattr(stream, "aclose", getattr(stream, "close", None))
        if close and isawaitable(closing := close()):
            await closing


def get_chunk_text(chunk: Any) -> str:  # noqa: PLR0911
    """Get the text of a chunk from any supported provider.

    Args:
        chunk: A string, or a chunk or event object from a provider SDK.

    Returns:
        The text, which is empty for chunks that carry something else, such
        as usage figures or a tool call.

    Raises:
        TypeError: If it is not known where the text of the chunk is

    """
    if isinstance(chunk, str):
        return chunk
    if isinstance(chunk, tuple):  # xAI: (response so far, chunk)
        return getattr(chunk[-1], "content", None) or ""
    if hasattr(chunk, "choices"):  # OpenAI, with a choice for each answer
        deltas = (c.delta for c in chunk.choices if not getattr(c, "index", 0))
        return getattr(next(deltas, None), "content", None) or ""
    if hasattr(chunk, "candidates"):  # Google
        return chunk.text or ""

    match getattr(chunk, "type", None):
        case "content_block_delta":  # Anthropic
            return getattr(chunk.delta, "text", None) or ""
        case "content-delta":  # Cohere
            message = getattr(chunk.delta, "message", None)
            content = getattr(message, "content", None)
            return getattr(content, "text", None) or ""

    # Other libraries, such as LangChain and Ollama
    for part in (chunk, getattr(chunk, "message", None)):
        if isinstance(content := getattr(part, "content", None), str):
            return content
    if chunk is None or hasattr(chunk, "type"):  # An event without text
        return ""
    raise TypeError(
        f"The text of a {type(chunk).__name__} chunk cannot be found. The "
        "LLM function has to yield text, or the chunks of a supported SDK."
    )
