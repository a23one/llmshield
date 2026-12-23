"""xAI provider for handling xAI SDK specifics.

Description:
    This module provides specialised handling for xAI SDK functions,
    using the official xai-sdk package (gRPC-based). It converts messages to
    the types of the SDK and calls the chat object that the SDK creates.

    The user should pass client.chat.create as the llm_func.

Classes:
    XAIProvider: Specialised provider for xAI SDK integration

Author:
    LLMShield by brainpolo, 2025-2026
"""

# Standard Library Imports
import json
import sys
from collections.abc import Callable
from typing import Any

# Local Imports
from .base import BaseLLMProvider, content_parts


class XAIProvider(BaseLLMProvider):
    """Provider for xAI SDK (gRPC-based).

    Handles the chat object pattern:
    client.chat.create(messages=...) -> chat.sample()

    The llm_func should be client.chat.create.
    """

    def prepare_multi_message_params(
        self,
        cloaked_messages: list[dict],
        stream: bool,
        **kwargs,
    ) -> tuple[dict[str, Any], bool]:
        """Prepare parameters for client.chat.create."""
        if "max_completion_tokens" in kwargs:
            kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
        if "tools" in kwargs:
            kwargs["tools"] = self._convert_tools(kwargs["tools"])
        messages = [self._convert_message(msg) for msg in cloaked_messages]
        return {**kwargs, "messages": messages}, stream

    def call(self, params: dict[str, Any], stream: bool) -> tuple[Any, bool]:
        """Create the chat, then get its response."""
        chat = self.llm_func(**params)
        return (chat.stream() if stream else chat.sample()), stream

    @staticmethod
    def _convert_message(msg: dict) -> Any:
        """Convert a message dict to a message of the xAI SDK."""
        # The LLM function is from the SDK, so the SDK has been imported
        sdk = sys.modules["xai_sdk.chat"]
        role = msg.get("role", "user")
        parts = content_parts(msg.get("content"))

        if role == "tool":
            return sdk.tool_result(
                "\n".join(parts), tool_call_id=msg.get("tool_call_id", "")
            )
        if role == "system":
            return sdk.system(*parts)
        if role != "assistant":
            return sdk.user(*parts)

        message = sdk.assistant(*filter(None, parts))
        for tool_call in msg.get("tool_calls") or []:
            func = tool_call.get("function", {})
            args = func.get("arguments", "")
            message.tool_calls.add(
                id=tool_call.get("id", ""),
                function={
                    "name": func.get("name", ""),
                    "arguments": (
                        args if isinstance(args, str) else json.dumps(args)
                    ),
                },
            )
        return message

    @staticmethod
    def _convert_tools(tools: list) -> list:
        """Convert OpenAI-style tools to xAI format.

        OpenAI: {"type": "function", "function":
                 {"name": ..., "parameters": {dict}}}
        xAI:    {"function":
                 {"name": ..., "parameters": "json_str"}}

        xAI protobuf Tool has no "type" field, and the
        Function.parameters field is a JSON string.
        """
        converted = []
        for tool in tools:
            if (
                isinstance(tool, dict)
                and tool.get("type") == "function"
                and "function" in tool
            ):
                func = dict(tool["function"])
                if "parameters" in func and isinstance(
                    func["parameters"], dict
                ):
                    func["parameters"] = json.dumps(func["parameters"])
                converted.append({"function": func})
            else:
                converted.append(tool)
        return converted

    @classmethod
    def can_handle(cls, llm_func: Callable) -> bool:
        """Check if this is an xAI SDK function."""
        func_module = getattr(llm_func, "__module__", None) or ""
        func_qualname = getattr(llm_func, "__qualname__", "")
        return "xai_sdk" in func_module or "xai_sdk" in func_qualname
