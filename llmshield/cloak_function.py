"""Function cloaking module.

Description:
    Google's SDK calls the Python functions that are given to it as tools,
    and sends their results straight back to the LLM. This module wraps such
    a function, so that it works with real values while the LLM only sees
    placeholders.

Functions:
    cloak_function: Wrap a function that an SDK calls

Note:
    This module is intended for internal use only. Users should interact
    with the LLMShield class rather than calling these functions directly.

Author:
    LLMShield by brainpolo, 2025-2026

"""

# Standard Library Imports
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from inspect import iscoroutinefunction
from typing import Any

# Local Imports
from .cloak_message import CloakText, cloak_values
from .uncloak_response import Restorer


def cloak_function(
    function: Callable[..., Any],
    cloak_text: CloakText,
    entity_map: dict[str, str],
) -> Callable[..., Any]:
    """Wrap a function that an SDK calls with arguments from the LLM.

    Args:
        function: The function, which can be asynchronous
        cloak_text: Function that cloaks a string
        entity_map: Mapping of placeholders to their original values

    Returns:
        Function with the same signature. The placeholders in its arguments
        are restored, and its result or error message is cloaked.

    """

    def restore(*args: Any, **kwargs: Any) -> tuple[list, dict[str, Any]]:
        """Restore the arguments."""
        return Restorer(entity_map).restore([list(args), kwargs])

    @contextmanager
    def cloak_errors() -> Iterator[None]:
        """Cloak the message of an error, which the LLM also receives."""
        try:
            yield
        except Exception as error:
            message = f"{type(error).__name__}: {cloak_text(str(error))}"
            raise RuntimeError(message) from error

    if iscoroutinefunction(function):

        @wraps(function)
        async def cloaked(*args: Any, **kwargs: Any) -> Any:
            args, kwargs = restore(*args, **kwargs)
            with cloak_errors():
                result = await function(*args, **kwargs)
                return cloak_values(result, cloak_text)

    else:

        @wraps(function)
        def cloaked(*args: Any, **kwargs: Any) -> Any:
            args, kwargs = restore(*args, **kwargs)
            with cloak_errors():
                return cloak_values(function(*args, **kwargs), cloak_text)

    return cloaked
