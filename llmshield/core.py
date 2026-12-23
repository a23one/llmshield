"""Core module for PII protection in LLM interactions.

Description:
    This module provides the main LLMShield class for protecting sensitive
    information in Large Language Model (LLM) interactions. It handles
    cloaking of sensitive entities in prompts before sending to LLMs, and
    uncloaking of responses to restore the original information.

Classes:
    LLMShield: Main class orchestrating entity detection, cloaking, and
        uncloaking

Key Features:
    - Entity detection and protection (names, emails, numbers, etc.)
    - Configurable delimiters for entity placeholders
    - Direct LLM function integration
    - Zero dependencies

Example:
    >>> shield = LLMShield()
    >>> (
    ...     safe_prompt,
    ...     entities,
    ... ) = shield.cloak(
    ...     "Hi, I'm John (john@example.com)"
    ... )
    >>> response = shield.uncloak(
    ...     llm_response,
    ...     entities,
    ... )

Author:
    LLMShield by brainpolo, 2025-2026

"""

# Standard Library Imports
import hashlib
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Generator,
    Iterable,
    Iterator,
)
from contextvars import ContextVar
from inspect import isawaitable
from typing import Any

# Local imports
from .cloak_function import cloak_function
from .cloak_message import cloak_content, cloak_message, to_dict
from .cloak_prompt import PromptCloaker
from .detection_utils import (
    is_anthropic_message_like,
    is_chatcompletion_like,
    is_cohere_response_like,
    is_google_response_like,
    is_xai_response_like,
)
from .entity_detector import Entity, EntityConfig, EntityDetector
from .error_handling import (
    validate_allowlist,
    validate_delimiters,
    validate_entity_map,
    validate_prompt_input,
)
from .exceptions import ValidationError
from .lru_cache import LRUCache
from .providers import get_provider
from .providers.base import BaseLLMProvider
from .uncloak_response import _uncloak_response
from .uncloak_stream_response import (
    uncloak_async_stream_response,
    uncloak_stream_response,
)
from .utils import (
    Message,
    PydanticLike,
    is_valid_delimiter,
    is_valid_stream_response,
)

DEFAULT_START_DELIMITER = "<"
DEFAULT_END_DELIMITER = ">"
DEFAULT_MAX_CACHE_SIZE = 1_000

# Arguments of ask() that hold system instructions, which are also cloaked
SYSTEM_PARAMS = ("system", "system_prompt", "system_instruction")

# Parameters that define what the response looks like, and are not cloaked
DEFINITION_PARAMS = ("tools", "response_format", "response_schema")

# The latest cloaker of a shield, separate for every thread and asynchronous
# task so that users of a shared shield never see each other's
_last_cloak: ContextVar[tuple["LLMShield", PromptCloaker] | None] = ContextVar(
    "llmshield_last_cloak", default=None
)


async def _as_async(chunks: Iterable[str]) -> AsyncGenerator[str, None]:
    """Yield from an iterable asynchronously."""
    for chunk in chunks:
        yield chunk


class LLMShield:
    """Main class for LLMShield protecting sensitive information in LLMs.

    Example:
        >>> from llmshield import (
        ...     LLMShield,
        ... )
        >>> shield = LLMShield()
        >>> (
        ...     cloaked_prompt,
        ...     entity_map,
        ... ) = shield.cloak(
        ...     "Hi, I'm John Doe (john.doe@example.com)"
        ... )
        >>> print(
        ...     cloaked_prompt
        ... )
        "Hi, I'm <PERSON_0> (<EMAIL_1>)"
        >>> llm_response = get_llm_response(
        ...     cloaked_prompt
        ... )  # Your LLM call
        >>> original = shield.uncloak(
        ...     llm_response,
        ...     entity_map,
        ... )

    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        start_delimiter: str = DEFAULT_START_DELIMITER,
        end_delimiter: str = DEFAULT_END_DELIMITER,
        llm_func: Callable[..., Any] | None = None,
        max_cache_size: int = DEFAULT_MAX_CACHE_SIZE,
        entity_config: EntityConfig | None = None,
        allowlist: list[str] | None = None,
    ) -> None:
        """Initialise LLMShield with selective entity protection.

        Args:
            start_delimiter: Character(s) to wrap entity placeholders
                (default: '<')
            end_delimiter: Character(s) to wrap entity placeholders
                (default: '>')
            llm_func: Optional function that calls your LLM (enables direct
                usage)
            max_cache_size: Maximum number of messages whose detected
                entities are remembered, so that earlier messages are not
                scanned again on every turn (default: DEFAULT_MAX_CACHE_SIZE)
            entity_config: Configuration for selective entity detection.
                If None, all types except CONCEPT are enabled.
            allowlist: Terms to exclude from PII cloaking
                (case-insensitive exact match). If None, nothing is
                excluded.

        """
        # Validate delimiters
        try:
            validate_delimiters(start_delimiter, end_delimiter)
        except ValidationError as e:
            raise ValidationError(f"Invalid delimiters: {e}") from e

        # Additional delimiter validation
        if not is_valid_delimiter(start_delimiter):
            raise ValidationError(
                f"Invalid start delimiter: '{start_delimiter}'"
            )
        if not is_valid_delimiter(end_delimiter):
            raise ValidationError(f"Invalid end delimiter: '{end_delimiter}'")

        # Validate LLM function
        if llm_func is not None and not callable(llm_func):
            raise ValidationError("llm_func must be a callable")

        self.start_delimiter = start_delimiter
        self.end_delimiter = end_delimiter
        self.entity_config = (
            entity_config if entity_config is not None else EntityConfig()
        )

        self.llm_func = llm_func
        self._provider: BaseLLMProvider | None = (
            get_provider(llm_func) if llm_func else None
        )

        self._allowlist = validate_allowlist(allowlist)

        self._detector = EntityDetector(self.entity_config)
        self._cache: LRUCache[bytes, tuple[Entity, ...]] = LRUCache(
            max_cache_size
        )

    @property
    def provider(self) -> BaseLLMProvider | None:
        """The detected LLM provider."""
        return self._provider

    @property
    def _last_entity_map(self) -> dict[str, str] | None:
        """Entity map of this shield's latest cloak call, if there is one."""
        cloaker = self._last_cloaker
        return cloaker.entity_map if cloaker else None

    @property
    def _last_cloaker(self) -> PromptCloaker | None:
        """Cloaker of this shield's latest cloak call, if there is one."""
        shield, cloaker = _last_cloak.get() or (None, None)
        return cloaker if shield is self else None

    def _detect_entities(self, text: str) -> tuple[Entity, ...]:
        """Detect the entities in a text, or recall them if seen before.

        Texts are remembered by their hash, so long documents take no space.
        """
        key = hashlib.blake2b(
            text.encode("utf-8", "surrogatepass"), digest_size=16
        ).digest()
        entities = self._cache.get(key)
        if entities is None:
            entities = tuple(self._detector.detect_entities(text))
            self._cache.put(key, entities)
        return entities

    def cloak(
        self,
        prompt: str | None,
        entity_map_param: dict[str, str] | None = None,
        allowlist: list[str] | frozenset[str] | None = None,
    ) -> tuple[str | None, dict[str, str]]:
        """Cloak sensitive information in the prompt.

        Args:
            prompt: The original prompt containing sensitive information.
            entity_map_param: Optional existing entity map to maintain
                consistency, to which new placeholders are added. Those in the
                prompt that are already in it are left as they are, as the
                prompt can have been cloaked before.
            allowlist: Additional terms to exclude from cloaking
                (merged with instance-level allowlist).

        Returns:
            Tuple of (cloaked_prompt, entity_mapping)

        """
        cloaker = self._create_cloaker(entity_map_param, allowlist)
        cloaked = cloaker.cloak(prompt or "")
        # There is no text beside a tool call
        return None if prompt is None else cloaked, cloaker.entity_map

    def _create_cloaker(
        self,
        entity_map: dict[str, str] | None,
        allowlist: Iterable[str] | None,
    ) -> PromptCloaker:
        """Create a cloaker for one text, or for all those of a call."""
        allowlist = self._allowlist | validate_allowlist(allowlist)
        last = self._last_cloaker
        if entity_map and last and last.resume(entity_map, allowlist):
            return last
        cloaker = PromptCloaker(
            self.start_delimiter,
            self.end_delimiter,
            entity_map={} if entity_map is None else entity_map,
            allowlist=allowlist,
            detect_entities=self._detect_entities,
        )
        _last_cloak.set((self, cloaker))
        return cloaker

    def uncloak(
        self,
        response: str | list[Any] | dict[str, Any] | PydanticLike,
        entity_map: dict[str, str] | None = None,
    ) -> str | list[Any] | dict[str, Any] | PydanticLike:
        """Restore original entities in the LLM response.

        It supports strings and structured outputs consisting of any
        combination
        of strings, lists, and dictionaries.

        For uncloaking stream responses, use the `stream_uncloak` method
        instead.

        Args:
            response: The LLM response containing placeholders. Supports both
                strings and structured outputs (dicts).
            entity_map: Mapping of placeholders to original values. If
                None, uses the mapping of the latest cloak call in the same
                thread or asynchronous task, if it was made by this shield.

        Returns:
            Response with original entities restored

        Raises:
            TypeError: If response parameters of invalid type.
            ValueError: If no entity mapping is provided and no previous
                cloak call.

        """
        # Validate inputs
        if not response:
            raise ValidationError("Response cannot be empty")

        # Check if response is valid type or LLM response
        valid_types = (str, list, dict, PydanticLike)
        if (
            not isinstance(response, valid_types)  # type: ignore
            and not is_chatcompletion_like(response)
            and not is_anthropic_message_like(response)
            and not is_xai_response_like(response)
            and not is_google_response_like(response)
            and not is_cohere_response_like(response)
        ):
            raise TypeError(
                f"Response must be in [str, list, dict] or a Pydantic model, "
                f"but got: {type(response)}!"
            )

        # Validate entity map
        try:
            entity_map = validate_entity_map(
                entity_map, self._last_entity_map, "Uncloak"
            )
        except ValidationError as e:
            raise ValidationError(f"Uncloak failed: {e}") from e

        return _uncloak_response(response, entity_map)

    def stream_uncloak(
        self,
        response_stream: Iterable[Any] | AsyncIterable[Any],
        entity_map: dict[str, str] | None = None,
    ) -> Generator[str, None, None] | AsyncGenerator[str, None]:
        """Restore original entities in streaming LLM responses.

        Text is passed on as soon as it arrives, and only held back while it
        could be the beginning of a placeholder.

        For non-stream responses, use the `uncloak` method instead.

        Limitations:
            - Only supports a response from a single LLM function call.
            - If the LLM was asked for several answers, only the first is
              given.

        Args:
            response_stream: Iterable of cloaked chunks, which can be strings
                or the chunks of a supported provider SDK. It can also be
                asynchronous.
            entity_map: Mapping of placeholders to original values. If
                None, uses the mapping of the latest cloak call in the same
                thread or asynchronous task, if it was made by this shield.

        Returns:
            Generator of uncloaked text. It is asynchronous if the stream is.

        """
        # Validate the inputs
        if not response_stream:
            msg = "Response stream cannot be empty"
            raise ValueError(msg)

        if not is_valid_stream_response(response_stream):
            msg = (
                "Response stream must be an iterable (excluding str, bytes, "
                "dict), "
                f"but got: {type(response_stream)}!"
            )
            raise TypeError(
                msg,
            )

        if entity_map is None:
            entity_map = self._last_entity_map
        if entity_map is None:
            msg = "No entity mapping provided or stored from previous cloak!"
            raise ValueError(msg)

        if isinstance(response_stream, AsyncIterable):
            return uncloak_async_stream_response(response_stream, entity_map)
        return uncloak_stream_response(response_stream, entity_map)

    # Factory methods, which take the same arguments as the constructor except
    # for entity_config
    @classmethod
    def disable_locations(cls, *args, **kwargs) -> "LLMShield":
        """Create a shield that ignores PLACE, IP_ADDRESS and URL."""
        config = EntityConfig.disable_locations()
        return cls(*args, entity_config=config, **kwargs)

    @classmethod
    def disable_persons(cls, *args, **kwargs) -> "LLMShield":
        """Create a shield that ignores PERSON."""
        config = EntityConfig.disable_persons()
        return cls(*args, entity_config=config, **kwargs)

    @classmethod
    def disable_contacts(cls, *args, **kwargs) -> "LLMShield":
        """Create a shield that ignores EMAIL and PHONE."""
        config = EntityConfig.disable_contacts()
        return cls(*args, entity_config=config, **kwargs)

    @classmethod
    def only_financial(cls, *args, **kwargs) -> "LLMShield":
        """Create a shield that only detects CREDIT_CARD."""
        config = EntityConfig.only_financial()
        return cls(*args, entity_config=config, **kwargs)

    @classmethod
    def enable_all(cls, *args, **kwargs) -> "LLMShield":
        """Create a shield that detects every type, including CONCEPT."""
        config = EntityConfig.enable_all()
        return cls(*args, entity_config=config, **kwargs)

    # Chaining methods
    def _with_config(self, config: EntityConfig) -> "LLMShield":
        """Create a new shield with updated configuration."""
        return LLMShield(
            start_delimiter=self.start_delimiter,
            end_delimiter=self.end_delimiter,
            llm_func=self.llm_func,
            max_cache_size=self._cache.capacity,
            entity_config=config,
            allowlist=(list(self._allowlist) if self._allowlist else None),
        )

    def without_locations(self) -> "LLMShield":
        """Disable location detection."""
        return self._with_config(self.entity_config.without_locations())

    def without_persons(self) -> "LLMShield":
        """Disable person detection."""
        return self._with_config(self.entity_config.without_persons())

    def without_contacts(self) -> "LLMShield":
        """Disable contact (email/phone) detection."""
        return self._with_config(self.entity_config.without_contacts())

    def without_organisations(self) -> "LLMShield":
        """Disable organisation detection."""
        return self._with_config(self.entity_config.without_organisations())

    def without_concepts(self) -> "LLMShield":
        """Disable concept detection."""
        return self._with_config(self.entity_config.without_concepts())

    def without_credit_cards(self) -> "LLMShield":
        """Disable credit card detection."""
        return self._with_config(self.entity_config.without_credit_cards())

    def without_emails(self) -> "LLMShield":
        """Disable email detection."""
        return self._with_config(self.entity_config.without_emails())

    def without_phones(self) -> "LLMShield":
        """Disable phone detection."""
        return self._with_config(self.entity_config.without_phones())

    def without_urls(self) -> "LLMShield":
        """Disable URL detection."""
        return self._with_config(self.entity_config.without_urls())

    def without_ips(self) -> "LLMShield":
        """Disable IP detection."""
        return self._with_config(self.entity_config.without_ips())

    def without_places(self) -> "LLMShield":
        """Disable place detection."""
        return self._with_config(self.entity_config.without_places())

    def with_all_enabled(self) -> "LLMShield":
        """Enable all entity types."""
        return self._with_config(self.entity_config.with_all_enabled())

    def with_only_financial(self) -> "LLMShield":
        """Enable only financial detection."""
        return self._with_config(self.entity_config.with_only_financial())

    def with_cache_size(self, size: int) -> "LLMShield":
        """Update how many messages have their entities remembered."""
        return LLMShield(
            start_delimiter=self.start_delimiter,
            end_delimiter=self.end_delimiter,
            llm_func=self.llm_func,
            max_cache_size=size,
            entity_config=self.entity_config,
            allowlist=(list(self._allowlist) if self._allowlist else None),
        )

    def ask(
        self,
        stream: bool = False,
        messages: list[Message | PydanticLike] | None = None,
        allowlist: list[str] | None = None,
        **kwargs,
    ) -> (
        str
        | Generator[str, None, None]
        | Awaitable[str | AsyncGenerator[str, None]]
    ):
        """Complete end-to-end LLM interaction with automatic protection.

        If the LLM function is asynchronous, await the result.

        NOTE: If you are using a structured output, ensure that your keys
        do not contain PII and that any keys that may contain PII are either
        string, lists, or dicts. Other types like int, float, are unable to be
        cloaked and will be returned as is.

        NOTE: Only text is cloaked: prompts, message content, tool calls and
        their results, and system instructions. Images and other files in a
        message are passed through to the LLM unchanged.

        Args:
            prompt/message: Original prompt with sensitive information. This
                    will be cloaked and passed to your LLM function. Do not
                    pass
                    both, and do not use any other parameter names as they are
                    unrecognised by the shield.
            stream: Whether the LLM Function is a stream or not. If True,
                    returns
                    a generator that yields incremental responses
                    following the OpenAI Realtime Streaming API. If False,
                    returns the complete response.
                    By default, this is False.
            messages: List of messages for multi-turn conversations. Each
                    is a dictionary with keys like "role" and "content", or
                    a message from an earlier response.
            allowlist: Terms to exclude from PII cloaking for this
                    call only (merged with instance-level allowlist).
                    Case-insensitive exact match.
            **kwargs: Additional arguments to pass to your LLM function,
                    such as:
                    - model: The model to use (e.g., "gpt-4")
                    - system_prompt: System instructions
                    - temperature: Sampling temperature
                    - max_tokens: Maximum tokens in response
                    etc.
        ! The arguments do not have to be in any specific order!

        Returns:
            The response of the LLM function, such as text or the object of an
            SDK, with original entities restored.

            Generator[str, None, None]: If stream is True, returns a generator
            that yields incremental responses, following the OpenAI Realtime
            Streaming API.

        ! Regardless of the specific implementation of the LLM Function,
        whenever the stream parameter is true, the function will return an
        generator. !

        Raises:
            ValueError: If no LLM function was provided during initialization,
                       if prompt is invalid, or if both prompt and message
                       are provided

        """
        # * 1. Validate inputs
        if self.llm_func is None:
            raise ValidationError(
                "No LLM function provided. Either provide llm_func in "
                "constructor or use cloak/uncloak separately."
            )

        # Validate using our validation utility
        prompt = kwargs.pop("prompt", None)
        message = kwargs.pop("message", None)
        if isinstance(messages, list):
            messages = [to_dict(msg) for msg in messages]
        try:
            validate_prompt_input(prompt, message, messages)
        except ValidationError as e:
            # Re-raise with more context
            raise ValidationError(f"Invalid input to ask(): {e}") from e

        # * 2. Cloak everything in reading order, into a new entity map. The
        # same conversation gets the same placeholders on every turn, so no
        # state has to be kept between calls.
        cloaker = self._create_cloaker(None, allowlist)
        cloak_text, entity_map = cloaker.cloak, cloaker.entity_map
        kwargs = self.provider.unpack_params(kwargs)

        # A tool can have a column "PHONE_1", which has to stay as it is
        for param in DEFINITION_PARAMS:
            cloaker.protect_labels(str(kwargs.get(param, "")))

        for param in SYSTEM_PARAMS:
            if param in kwargs:
                kwargs[param] = cloak_content(kwargs[param], cloak_text)

        if self.provider.calls_functions and kwargs.get("tools"):
            kwargs["tools"] = [
                cloak_function(tool, cloak_text, entity_map)
                if callable(tool)
                else tool
                for tool in kwargs["tools"]
            ]

        if messages is None:
            input_param = "prompt" if message is None else "message"
            prompt = cloak_text(prompt if message is None else message)
        else:
            messages = [cloak_message(msg, cloak_text) for msg in messages]

        # These come last, as they can be different on every turn, and must
        # not change the placeholders of the conversation
        texts = {
            param: kwargs[param]
            for param in self.provider.text_params
            if param in kwargs
        }
        kwargs |= cloak_message(texts, cloak_text)

        # * 3. Call the LLM with the protected payload
        if messages is None:
            response, is_stream = self.provider.execute_single_message(
                prompt, input_param, stream, **kwargs
            )
        else:
            response, is_stream = self.provider.execute_multi_message(
                messages, stream, **kwargs
            )

        # * 4. Uncloak the response
        if isawaitable(response):
            return self._uncloak_awaitable(response, is_stream, entity_map)
        return self._uncloak_any(response, is_stream, entity_map)

    def _uncloak_any(
        self, response: Any, is_stream: bool, entity_map: dict[str, str]
    ) -> Any:
        """Uncloak a complete or a streaming response, or an empty one.

        The LLM has already been called, so a response of any type is given
        back, even one that uncloak() would refuse.
        """
        if not response:
            return iter(()) if is_stream else response
        if (is_stream and is_valid_stream_response(response)) or isinstance(
            response, Iterator | AsyncIterator
        ):
            return self.stream_uncloak(response, entity_map)
        # If the LLM function does not stream, the answer is given in one go
        restored = _uncloak_response(response, entity_map)
        return iter([restored]) if is_stream else restored

    async def _uncloak_awaitable(
        self,
        response: Awaitable[Any],
        is_stream: bool,
        entity_map: dict[str, str],
    ) -> Any:
        """Uncloak the response of an asynchronous LLM function."""
        result = self._uncloak_any(await response, is_stream, entity_map)
        if is_stream and not isinstance(result, AsyncIterable):
            return _as_async(result)
        return result
