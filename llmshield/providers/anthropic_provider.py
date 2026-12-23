"""Anthropic provider for handling Anthropic API specifics.

Description:
    This module provides specialised handling for Anthropic API functions,
    including message format conversion, tool calling support, and proper
    parameter handling. It manages conversion between LLMShield's standard
    format and Anthropic's expected parameters.

Classes:
    AnthropicProvider: Specialised provider for Anthropic API integration

Author:
    LLMShield by brainpolo, 2025-2026
"""

# Standard Library Imports
from collections.abc import Callable
from typing import Any

# Local Imports
from .base import BaseLLMProvider, parse_arguments, takes_plain_text


def _to_blocks(content: str | list | None) -> list:
    """Convert text to a list of content blocks."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    return content or []


class AnthropicProvider(BaseLLMProvider):
    """Provider for Anthropic Claude APIs."""

    def prepare_multi_message_params(
        self, cloaked_messages: list[dict], stream: bool, **kwargs
    ) -> tuple[dict[str, Any], bool]:
        """Prepare parameters for Anthropic multi-message calls."""
        # System messages are a top-level parameter
        system = [
            text
            for text in (
                kwargs.get("system"),
                *(
                    msg.get("content")
                    for msg in cloaked_messages
                    if msg.get("role") == "system"
                ),
            )
            if text
        ]
        if all(isinstance(text, str) for text in system):
            system = "\n".join(system)
        else:
            system = [block for text in system for block in _to_blocks(text)]
        if system:
            kwargs["system"] = system

        if "tools" in kwargs:
            kwargs["tools"] = self._convert_tools(kwargs["tools"])

        return super().prepare_multi_message_params(
            self._convert_messages_to_anthropic_format(
                [m for m in cloaked_messages if m.get("role") != "system"]
            ),
            stream,
            **kwargs,
        )

    def _convert_messages_to_anthropic_format(
        self, messages: list[dict]
    ) -> list[dict]:
        """Convert messages to Anthropic's expected format.

        Tool calls and their results become content blocks. All results of
        one turn go in a single user message, as Anthropic requires.
        """
        converted: list[dict] = []
        results: list[dict] | None = None  # Results of the current turn

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content")

            if role == "tool" or (role == "user" and "tool_call_id" in msg):
                if results is None:
                    results = []
                    converted.append({"role": "user", "content": results})
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.get("tool_call_id", ""),
                        "content": content or "",
                    }
                )
                continue

            results = None
            if role == "assistant" and msg.get("tool_calls"):
                content = [
                    *_to_blocks(content),
                    *map(self._convert_tool_call, msg["tool_calls"]),
                ]
            converted.append({"role": role, "content": content})

        return converted

    def _convert_tool_call(self, tool_call: dict) -> dict:
        """Convert an OpenAI-style tool call to a tool use block."""
        func = tool_call.get("function", {})
        return {
            "type": "tool_use",
            "id": tool_call.get("id", ""),
            "name": func.get("name", ""),
            "input": parse_arguments(func.get("arguments")),
        }

    @staticmethod
    def _convert_tools(tools: list[dict]) -> list[dict]:
        """Convert OpenAI-style tool definitions to Anthropic format.

        OpenAI: {"type": "function", "function": {"name": ...,
                 "parameters": ...}}
        Anthropic: {"name": ..., "input_schema": ...}
        """
        converted = []
        for tool in tools:
            if tool.get("type") == "function" and "function" in tool:
                func = tool["function"]
                converted.append(
                    {
                        "name": func["name"],
                        "description": func.get("description", ""),
                        "input_schema": func.get("parameters", {}),
                    }
                )
            else:
                converted.append(tool)
        return converted

    @classmethod
    def can_handle(cls, llm_func: Callable) -> bool:
        """Check if this is an Anthropic API function."""
        func_qualname = getattr(llm_func, "__qualname__", "")
        func_module = (getattr(llm_func, "__module__", None) or "").lower()

        return func_module.startswith("anthropic.") or (
            (
                "anthropic" in func_module
                or "claude" in func_module
                or "messages.create" in func_qualname
            )
            and not takes_plain_text(llm_func)
        )
