"""Cohere provider for handling Cohere API specifics.

Description:
    This module provides specialised handling for the Cohere V2
    SDK (cohere package). It manages streaming via the separate
    chat_stream() method and handles parameter conversion.

    The user should pass client.chat as the llm_func.

Classes:
    CohereProvider: Specialised provider for Cohere integration

Author:
    LLMShield by brainpolo, 2025-2026
"""

# Standard Library Imports
from collections.abc import Callable
from typing import Any

# Local Imports
from .base import BaseLLMProvider

_MAX_CLOSURE_DEPTH = 5


class CohereProvider(BaseLLMProvider):
    """Provider for Cohere V2 API.

    Handles the Cohere chat API which is OpenAI-compatible
    for inputs but has a different response structure:
    response.message.content[0].text instead of
    response.choices[0].message.content.

    Streaming uses a separate chat_stream() method.

    The llm_func should be client.chat.
    """

    # The last two are of the V1 API
    text_params = ("documents", "chat_history", "preamble")

    def __init__(self, llm_func: Callable):
        """Initialise the Cohere provider.

        Caches the chat_stream function for streaming support.
        The Cohere SDK wraps methods with decorators that
        strip __self__, so we walk the closure chain to find
        the parent client object.

        Args:
            llm_func: The client.chat function

        """
        super().__init__(llm_func)
        self._chat_stream = self._find_stream_func()

    def _find_stream_func(self) -> Callable | None:
        """Find the chat_stream sibling on the parent client.

        Tries __self__ first (standard bound methods), then
        walks the closure chain for decorated methods where
        __self__ has been stripped by SDK wrappers.

        Returns:
            Stream function or None if unavailable

        """
        client = getattr(self.llm_func, "__self__", None)
        if client is not None:
            return self._get_chat_stream(client)

        return self._walk_closures(self.llm_func)

    @staticmethod
    def _get_chat_stream(client: Any) -> Callable | None:
        """Extract chat_stream from a client object."""
        func = getattr(client, "chat_stream", None)
        if func is not None and callable(func):
            return func
        return None

    def _walk_closures(
        self,
        func: Any,
        depth: int = 0,
    ) -> Callable | None:
        """Walk closure cells to find a bound method's client.

        Inspects only the function's own closure chain (not
        the GC heap), bounded to 5 levels deep.

        """
        if depth >= _MAX_CLOSURE_DEPTH:
            return None
        closure = getattr(func, "__closure__", None)
        if not closure:
            return None
        for cell in closure:
            try:
                val = cell.cell_contents
            except ValueError:  # pragma: no cover
                continue
            client = getattr(val, "__self__", None)
            if client is not None:
                result = self._get_chat_stream(client)
                if result is not None:
                    return result
            if callable(val):
                result = self._walk_closures(val, depth + 1)
                if result is not None:
                    return result
        return None

    def prepare_multi_message_params(
        self,
        cloaked_messages: list[dict],
        stream: bool,
        **kwargs,
    ) -> tuple[dict[str, Any], bool]:
        """Prepare parameters for Cohere, which has no stream parameter."""
        return {**kwargs, "messages": cloaked_messages}, stream

    def call(self, params: dict[str, Any], stream: bool) -> tuple[Any, bool]:
        """Call Cohere, which streams through a separate function."""
        if stream and self._chat_stream is not None:
            return self._chat_stream(**params), True
        return self.llm_func(**params), False

    @classmethod
    def can_handle(cls, llm_func: Callable) -> bool:
        """Check if this is a Cohere API function."""
        func_module = getattr(llm_func, "__module__", None) or ""
        return func_module == "cohere" or func_module.startswith("cohere.")
