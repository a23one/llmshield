"""Base provider class for LLM API handling.

Description:
    This module defines the abstract base class for LLM providers. All provider
    implementations must inherit from this class and implement the required
    methods for parameter preparation and API compatibility checking.

Classes:
    BaseLLMProvider: Abstract base class for LLM provider implementations

Functions:
    has_param: Check if a function has a parameter of a given name
    takes_plain_text: Check if a function takes text instead of messages
    content_parts: List the parts of a message content
    parse_arguments: Parse the arguments of a tool call

Author:
    LLMShield by brainpolo, 2025-2026
"""

# Standard Library Imports
import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from inspect import Parameter, signature
from typing import Any


def has_param(llm_func: Callable, name: str) -> bool:
    """Check if a function has a parameter of the given name.

    Args:
        llm_func: The function to inspect
        name: The parameter name

    Returns:
        True if the parameter is named in the signature of the function

    """
    try:
        return name in signature(llm_func).parameters
    except (TypeError, ValueError):  # No signature, e.g. some C functions
        return False


def takes_plain_text(llm_func: Callable) -> bool:
    """Check if a function takes a prompt or message instead of messages.

    Args:
        llm_func: The function to inspect

    Returns:
        True for functions such as `def create_summary(prompt)`, which are
        not from a provider SDK, whatever their name looks like

    """
    return has_param(llm_func, "prompt") or has_param(llm_func, "message")


def content_parts(content: Any) -> list[Any]:
    """List the parts of a message content, with text blocks as strings.

    Args:
        content: Text, a list of content blocks, or None

    Returns:
        List of strings, and of blocks that hold something other than text

    """
    if not isinstance(content, list):
        return [content or ""]
    return [
        block["text"] if isinstance(block, dict) and "text" in block else block
        for block in content
    ]


def parse_arguments(arguments: Any) -> dict[str, Any]:
    """Parse the arguments of a tool call, for a provider that needs a dict.

    Args:
        arguments: JSON text, a dict, or None

    Returns:
        The arguments. Text that is not a JSON object, such as an answer that
        was cut off, is kept as the value of "INVALID_JSON", as Anthropic
        recommends.

    """
    if not arguments:
        return {}
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = json.loads(arguments)
    except ValueError:
        parsed = None
    return parsed if isinstance(parsed, dict) else {"INVALID_JSON": arguments}


class BaseLLMProvider(ABC):
    """Base class for LLM provider implementations.

    This defines the interface that all provider classes must implement
    to handle provider-specific parameter formatting and API quirks.
    """

    # Whether the SDK calls the functions in `tools` itself, and sends their
    # results to the LLM. If so, they are wrapped to protect the results.
    calls_functions = False

    # Parameters of the API that hold text, besides the messages and system
    # instructions. They are cloaked too.
    text_params: tuple[str, ...] = ()

    def __init__(self, llm_func: Callable):
        """Initialise the provider with the LLM function.

        Args:
            llm_func: The LLM function to wrap

        """
        self.llm_func = llm_func
        self.func_name = getattr(llm_func, "__name__", "")
        self.func_qualname = getattr(llm_func, "__qualname__", "")
        self.func_module = getattr(llm_func, "__module__", "")

    def unpack_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Bring system instructions to the top level, to be cloaked.

        Default leaves the parameters as they are. Subclasses override this
        if their API nests system instructions within another parameter.

        Args:
            params: The additional parameters given by the user

        Returns:
            The parameters to cloak and pass on

        """
        return params

    def prepare_single_message_params(
        self,
        cloaked_text: str,
        input_param: str,
        stream: bool,
        **kwargs,
    ) -> tuple[dict[str, Any], bool]:
        """Prepare parameters for single message calls.

        Default converts to messages format. Subclasses may
        override for provider-specific formatting.

        Args:
            cloaked_text: The cloaked message content
            input_param: Original parameter name
            stream: Whether streaming is requested
            **kwargs: Additional parameters

        Returns:
            Tuple of (prepared_params, updated_stream_flag)

        """
        kwargs.pop(input_param, None)
        messages = [{"role": "user", "content": cloaked_text}]
        return self.prepare_multi_message_params(messages, stream, **kwargs)

    def prepare_multi_message_params(
        self,
        cloaked_messages: list[dict],
        stream: bool,
        **kwargs,
    ) -> tuple[dict[str, Any], bool]:
        """Prepare parameters for multi-message calls.

        Default passes messages through. Subclasses may
        override for provider-specific formatting.

        Args:
            cloaked_messages: List of cloaked message dicts
            stream: Whether streaming is requested
            **kwargs: Additional parameters

        Returns:
            Tuple of (prepared_params, updated_stream_flag)

        """
        return self._add_stream(
            {**kwargs, "messages": cloaked_messages}, stream
        )

    def _add_stream(
        self, params: dict[str, Any], stream: bool
    ) -> tuple[dict[str, Any], bool]:
        """Tell the function whether to stream, if it can be told."""
        if self._accepts_stream():
            params["stream"] = stream
        return params, stream

    def _accepts_stream(self) -> bool:
        """Check if the function has a stream parameter or takes any."""
        try:
            params = signature(self.llm_func).parameters
        except (TypeError, ValueError):  # No signature, so assume it does
            return True
        return "stream" in params or any(
            param.kind is Parameter.VAR_KEYWORD for param in params.values()
        )

    def execute_single_message(
        self,
        cloaked_text: str,
        input_param: str,
        stream: bool,
        **kwargs,
    ) -> tuple[Any, bool]:
        """Execute a single-message LLM call.

        Args:
            cloaked_text: The cloaked message content
            input_param: Original parameter name
            stream: Whether streaming is requested
            **kwargs: Additional parameters

        Returns:
            Tuple of (llm_response, actual_stream_flag)

        """
        params, stream = self.prepare_single_message_params(
            cloaked_text, input_param, stream, **kwargs
        )
        return self.call(params, stream)

    def execute_multi_message(
        self,
        cloaked_messages: list[dict],
        stream: bool,
        **kwargs,
    ) -> tuple[Any, bool]:
        """Execute a multi-message LLM call.

        Args:
            cloaked_messages: List of cloaked message dicts
            stream: Whether streaming is requested
            **kwargs: Additional parameters

        Returns:
            Tuple of (llm_response, actual_stream_flag)

        """
        params, stream = self.prepare_multi_message_params(
            cloaked_messages, stream, **kwargs
        )
        return self.call(params, stream)

    def call(self, params: dict[str, Any], stream: bool) -> tuple[Any, bool]:
        """Call the LLM function with prepared parameters.

        Subclasses override this if their API streams through another
        function or needs more than one call.

        Args:
            params: The prepared parameters
            stream: Whether streaming is requested

        Returns:
            Tuple of (llm_response, actual_stream_flag)

        """
        return self.llm_func(**params), stream

    @classmethod
    @abstractmethod
    def can_handle(cls, llm_func: Callable) -> bool:
        """Check if this provider can handle the given LLM function.

        Args:
            llm_func: The LLM function to check

        Returns:
            True if this provider can handle the function

        """
        raise NotImplementedError
