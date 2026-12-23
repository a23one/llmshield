"""Google GenAI provider for handling Google Gemini SDK.

Description:
    This module provides specialised handling for the Google GenAI
    SDK (google-genai package). It manages the Content/Part message
    format and GenerateContentConfig required by Google's API.

    The user should pass client.models.generate_content as the
    llm_func.

Classes:
    GoogleProvider: Specialised provider for Google GenAI integration

Author:
    LLMShield by brainpolo, 2025-2026
"""

# Standard Library Imports
from collections.abc import Callable
from typing import Any

# Local Imports
from .base import BaseLLMProvider, content_parts, parse_arguments


def _function_response(name: str, response: dict) -> dict:
    """Create a part that holds a tool call or its result."""
    return {"function_response": {"name": name, "response": response}}


class GoogleProvider(BaseLLMProvider):
    """Provider for Google GenAI SDK (google-genai).

    Handles the Content/Part message format, using the dicts that the SDK
    accepts in place of its own types:
    {"role": ..., "parts": [{"text": ...}]}

    System messages go into the config as
    system_instruction. Role 'assistant' maps to 'model'.

    The llm_func should be client.models.generate_content.
    """

    calls_functions = True

    def unpack_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Unpack the config, whose system_instruction must be cloaked.

        Every parameter other than the model becomes a part of the config
        again when the call is made. Parameters given directly take
        precedence over those in the config.
        """
        config = dict(params.pop("config", None) or {})
        given = {
            name: value for name, value in config.items() if value is not None
        }
        given |= params
        # The SDK also accepts the spelling of Google's REST API
        if "systemInstruction" in given:
            given["system_instruction"] = given.pop("systemInstruction")
        return given

    def prepare_multi_message_params(
        self,
        cloaked_messages: list[dict],
        stream: bool,
        **kwargs,
    ) -> tuple[dict[str, Any], bool]:
        """Prepare parameters for Google calls.

        Converts messages to the Content/Part format, and puts all
        parameters except the model in the config.
        """
        contents, system_text = self._convert_messages(cloaked_messages)
        params: dict[str, Any] = {"contents": contents}
        if "model" in kwargs:
            params["model"] = kwargs.pop("model")

        config = self._build_config(system_text, kwargs)
        if config:
            params["config"] = config
        return params, stream

    def call(self, params: dict[str, Any], stream: bool) -> tuple[Any, bool]:
        """Call Google, which streams through a separate function."""
        models = getattr(self.llm_func, "__self__", None)
        stream_func = getattr(models, "generate_content_stream", None)
        if stream and stream_func is not None:
            return stream_func(**params), True
        return self.llm_func(**params), False

    @staticmethod
    def _convert_messages(
        messages: list[dict],
    ) -> tuple[list[dict], str | None]:
        """Convert message dicts to Google's format.

        Extracts system messages as system_instruction and
        converts user/assistant messages to contents.
        Handles OpenAI-style tool call and tool result
        messages by converting to Google's format.

        Args:
            messages: List of message dicts with role/content

        Returns:
            Tuple of (contents list, system_instruction)

        """
        contents = []
        system_parts: list[str] = []
        tool_call_names: dict[str, str] = {}

        for msg in messages:
            role = msg.get("role", "user")
            parts = content_parts(msg.get("content"))

            if role == "system":
                system_parts += filter(None, parts)
                continue

            if role == "tool":
                name = msg.get("name") or tool_call_names.get(
                    msg.get("tool_call_id", ""), "tool"
                )
                result = {"result": "\n".join(parts)}
                contents.append(
                    {
                        "role": "user",
                        "parts": [_function_response(name, result)],
                    }
                )
                continue

            tool_calls = role == "assistant" and msg.get("tool_calls") or []
            google_parts = [
                {"text": part} if isinstance(part, str) else part
                for part in parts
                if part or not tool_calls
            ]
            for tool_call in tool_calls:
                func = tool_call.get("function", {})
                name = func.get("name", "")
                tool_call_names[tool_call.get("id", "")] = name
                args = parse_arguments(func.get("arguments"))
                google_parts.append(_function_response(name, {"call": args}))
            contents.append(
                {
                    "role": "model" if role == "assistant" else role,
                    "parts": google_parts,
                }
            )

        return contents, "\n".join(system_parts) or None

    @classmethod
    def _build_config(
        cls, system_text: str | None, kwargs: dict
    ) -> dict[str, Any]:
        """Build the config from the parameters other than the model.

        Args:
            system_text: System instruction from messages
            kwargs: Config parameters, in Google's or in OpenAI's format

        Returns:
            Config, which is empty if there are no parameters

        """
        config = dict(kwargs)

        if system_text:
            given = config.get("system_instruction") or []
            if isinstance(given, dict):
                given = given.get("parts") or []
            config["system_instruction"] = (
                [*(given if isinstance(given, list) else [given]), system_text]
                if given
                else system_text
            )

        # Translate max_tokens -> max_output_tokens
        max_tokens = config.pop("max_tokens", None)
        if max_tokens is not None:
            config.setdefault("max_output_tokens", max_tokens)

        if "tools" in config:
            config["tools"] = cls._convert_tools(config["tools"])
        return config

    @staticmethod
    def _convert_tools(tools: list) -> list:
        """Convert OpenAI-style tools to Google format.

        OpenAI: [{"type": "function", "function":
                  {"name": ..., "parameters": ...}}]
        Google: [{"function_declarations":
                  [{"name": ..., "parameters": ...}]}]
        """
        declarations = []
        passthrough = []
        for tool in tools:
            if (
                isinstance(tool, dict)
                and tool.get("type") == "function"
                and "function" in tool
            ):
                func = tool["function"]
                declarations.append(
                    {
                        "name": func["name"],
                        "description": func.get("description", ""),
                        "parameters": func.get("parameters", {}),
                    }
                )
            else:
                passthrough.append(tool)
        if declarations:
            passthrough.append({"function_declarations": declarations})
        return passthrough

    @classmethod
    def can_handle(cls, llm_func: Callable) -> bool:
        """Check if this is a Google GenAI function."""
        func_module = getattr(llm_func, "__module__", None) or ""
        return "google.genai" in func_module
