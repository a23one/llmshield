"""Name forms module.

Description:
    This module finds the other names that a person or an organisation goes
    by. "Priya Sharma" is also called "Priya" or "Ms Sharma", and "Acme Corp"
    is also called "Acme".

Classes:
    NameForm: How a name relates to the first name with the same number

Functions:
    shorter_forms: List the ways to shorten a name
    revealing_forms: List the shorter names that have to be hidden too

Note:
    This module is intended for internal use only. Users should interact
    with the LLMShield class rather than calling these functions directly.

Author:
    LLMShield by brainpolo, 2025-2026

"""

# Standard Library Imports
from enum import StrEnum

# Local Imports
from .cache.entity_cache import get_entity_cache
from .entity_detector import EntityType
from .matchers.lists import EN_FUNCTION_WORDS, EN_MONTHS, EN_ORG_COMPONENTS

MAX_NAME_LENGTH = 100  # Longer text is not a name, so is not shortened


class NameForm(StrEnum):
    """How a name relates to the first name with the same number."""

    FIRST = "FIRST"  # "Priya", after "Priya Sharma"
    LAST = "LAST"  # "Sharma", after "Priya Sharma"
    SHORT = "SHORT"  # "Acme", after "Acme Corp"
    FULL = "FULL"  # "Priya Sharma", after "Priya"


def shorter_forms(name: str, kind: EntityType) -> dict[str, NameForm]:
    """List the ways to shorten the name of a person or organisation.

    Args:
        name: The name, such as "Grace Van Buren" or "Acme Corp"
        kind: Type of the name

    Returns:
        Shorter names and how they relate to the name. A single letter is
        not one, as in "Priya S".

    """
    is_name = kind in (EntityType.PERSON, EntityType.ORGANISATION)
    if not is_name or len(name) > MAX_NAME_LENGTH:
        return {}
    words = name.split()
    if not words[1:]:
        return {}
    if kind is EntityType.ORGANISATION:
        while words[1:] and words[-1].rstrip(".") in EN_ORG_COMPONENTS:
            words.pop()
        forms = {" ".join(words).rstrip(","): NameForm.SHORT}
    else:
        forms = {
            " ".join(words[:-1]): NameForm.SHORT,  # "Ana Ruiz" Vega
            f"{words[0]} {words[-1]}": NameForm.SHORT,  # "Grace" J. "Young"
            " ".join(words[1:]): NameForm.LAST,  # Grace "Van Buren"
            words[-1]: NameForm.LAST,
            words[0]: NameForm.FIRST,
        }
    return {
        shorter: form
        for shorter, form in forms.items()
        if len(shorter) > 1 and shorter != name
    }


def revealing_forms(name: str, kind: EntityType) -> list[str]:
    """List the shorter names that have to be hidden too.

    They can look like ordinary words, so are not detected on their own. An
    example is "Baker" for "Emma Baker".

    Args:
        name: The name of a person or organisation
        kind: Type of the name

    Returns:
        Shorter names, without any for a person whose first name is unknown,
        as it may not be a person ("Kubernetes Pod")

    """
    forms = shorter_forms(name, kind)
    if forms and kind is EntityType.PERSON:
        first_name = name.split(maxsplit=1)[0].lower()
        if not get_entity_cache().is_first_name(first_name):
            return []
    return [
        shorter
        for shorter in forms
        if shorter.lower() not in EN_FUNCTION_WORDS
        and shorter.lower() not in EN_MONTHS
    ]
