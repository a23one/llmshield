"""Default provider for unknown/generic LLM functions.

Description:
    This module implements the default provider that serves as a fallback for
    handling generic LLM functions. It attempts to handle unknown LLM APIs by
    inspecting their parameter names and making reasonable assumptions about
    how to prepare the parameters.

Classes:
    DefaultProvider: Fallback provider for generic LLM function handling

Author:
    LLMShield by brainpolo, 2025-2026
"""

# Standard Library Imports
from collections.abc import Callable
from typing import Any

# Local Imports
from .base import BaseLLMProvider, has_param, takes_plain_text


class DefaultProvider(BaseLLMProvider):
    """Default provider for unknown LLM functions.

    This provider attempts to handle generic LLM functions by inspecting
    their parameter names and making reasonable assumptions.
    """

    def prepare_single_message_params(
        self, cloaked_text: str, input_param: str, stream: bool, **kwargs
    ) -> tuple[dict[str, Any], bool]:
        """Prepare parameters for generic single message calls."""
        if has_param(self.llm_func, "messages") and not takes_plain_text(
            self.llm_func
        ):
            return super().prepare_single_message_params(
                cloaked_text, input_param, stream, **kwargs
            )
        kwargs.pop(input_param, None)
        text_param = (
            "message" if has_param(self.llm_func, "message") else "prompt"
        )
        return self._add_stream({**kwargs, text_param: cloaked_text}, stream)

    @classmethod
    def can_handle(cls, llm_func: Callable) -> bool:
        """Check if this provider can handle any function as fallback."""
        return True  # This is the fallback provider
