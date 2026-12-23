"""Utility functions for response detection.

Description:
    This module tells which provider a response is from, by its attributes.

Functions:
    is_chatcompletion_like: Check if object is a ChatCompletion
    is_anthropic_message_like: Check if object is an Anthropic Message
    is_google_response_like: Check if object is a Google GenAI response
    is_cohere_response_like: Check if object is a Cohere response
    is_xai_response_like: Check if object is an xAI response

Author:
    LLMShield by brainpolo, 2025-2026
"""

from typing import Any


def is_chatcompletion_like(obj: Any) -> bool:
    """Check if object appears to be a ChatCompletion response.

    ChatCompletion-like objects have both 'choices' and 'model' attributes.
    The choices list may be empty in some cases.

    Args:
        obj: Object to check

    Returns:
        True if object appears to be a ChatCompletion, False otherwise

    """
    return hasattr(obj, "choices") and hasattr(obj, "model")


def is_anthropic_message_like(obj: Any) -> bool:
    """Check if object appears to be an Anthropic Message response.

    Anthropic Message objects have 'content', 'model', and 'role' attributes.

    Args:
        obj: Object to check

    Returns:
        True if object appears to be an Anthropic Message, False otherwise

    """
    return (
        hasattr(obj, "content")
        and hasattr(obj, "model")
        and hasattr(obj, "role")
    )


def is_xai_response_like(obj: Any) -> bool:
    """Check if object appears to be an xAI SDK response.

    Checks for xai_sdk type first, then falls back to duck-typing:
    xAI responses have 'content' and 'usage' attributes but
    lack 'choices' (OpenAI) and 'model' (Anthropic/OpenAI).

    Args:
        obj: Object to check

    Returns:
        True if object appears to be an xAI response

    """
    obj_module = getattr(type(obj), "__module__", "")
    if "xai_sdk" in obj_module:
        return True
    return (
        hasattr(obj, "content")
        and hasattr(obj, "usage")
        and not hasattr(obj, "choices")
        and not hasattr(obj, "role")
    )


def is_google_response_like(obj: Any) -> bool:
    """Check if object appears to be a Google GenAI response.

    Google GenerateContentResponse objects have 'candidates'
    and 'usage_metadata' attributes but lack 'choices' (OpenAI).

    Args:
        obj: Object to check

    Returns:
        True if object appears to be a Google response

    """
    return (
        hasattr(obj, "candidates")
        and hasattr(obj, "usage_metadata")
        and not hasattr(obj, "choices")
    )


def is_cohere_response_like(obj: Any) -> bool:
    """Check if object appears to be a Cohere V2 response.

    Checks for cohere module first, then falls back to duck-typing:
    Cohere responses have 'message' and 'finish_reason' attributes
    but lack 'choices' (OpenAI) and 'candidates' (Google).

    Args:
        obj: Object to check

    Returns:
        True if object appears to be a Cohere response

    """
    obj_module = getattr(type(obj), "__module__", "")
    if obj_module == "cohere" or obj_module.startswith("cohere."):
        return True
    return (
        hasattr(obj, "message")
        and hasattr(obj, "finish_reason")
        and not hasattr(obj, "choices")
        and not hasattr(obj, "candidates")
        and not hasattr(obj, "role")
    )
