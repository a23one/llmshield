"""OpenAI provider for handling OpenAI API specifics.

Description:
    This module provides specialised handling for OpenAI API functions,
    including both standard and beta APIs. It manages parameter conversion
    to OpenAI's expected format and handles streaming capabilities based
    on API version detection.

Classes:
    OpenAIProvider: Specialised provider for OpenAI API integration

Author:
    LLMShield by brainpolo, 2025-2026
"""

# Standard Library Imports
import warnings
from collections.abc import Callable
from typing import Any

# Local Imports
from .base import BaseLLMProvider, takes_plain_text


class OpenAIProvider(BaseLLMProvider):
    """Provider for OpenAI APIs (standard and beta)."""

    text_params = ("prediction",)

    def __init__(self, llm_func: Callable):
        """Initialise OpenAI provider."""
        super().__init__(llm_func)
        self.is_beta_api = self._detect_beta_api()

    def _detect_beta_api(self) -> bool:
        """Detect if this is a beta API function."""
        return (
            "beta" in self.func_qualname
            or "beta" in self.func_module
            or "parse" in self.func_name
        )

    def prepare_multi_message_params(
        self, cloaked_messages: list[dict], stream: bool, **kwargs
    ) -> tuple[dict[str, Any], bool]:
        """Prepare parameters for OpenAI multi-message calls."""
        params, stream = super().prepare_multi_message_params(
            cloaked_messages, stream, **kwargs
        )
        if self.is_beta_api:
            if stream:
                warnings.warn(
                    f"{self.func_name} does not support streaming, so the "
                    "response will arrive in one go",
                    stacklevel=2,
                )
            # Beta APIs don't accept stream parameter at all
            params.pop("stream", None)
            return params, False
        return params, stream

    @classmethod
    def can_handle(cls, llm_func: Callable) -> bool:
        """Check if this is an OpenAI API function."""
        func_name = getattr(llm_func, "__name__", "")
        func_qualname = getattr(llm_func, "__qualname__", "")
        func_module = getattr(llm_func, "__module__", None) or ""

        looks_like_openai = (
            "chat.completions.create" in func_qualname
            or "chat.completions.parse" in func_qualname
            or "create" in func_name
            or "parse" in func_name
        )
        return looks_like_openai and (
            func_module.startswith("openai.") or not takes_plain_text(llm_func)
        )
