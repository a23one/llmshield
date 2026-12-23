"""Prompt cloaking module.

Description:
    This module handles the replacement of sensitive entities in prompts with
    secure placeholders before sending to LLMs. It maintains a mapping of
    placeholders to original values for later restoration.

Classes:
    PromptCloaker: Cloaks texts that share an entity map

Note:
    This module is intended for internal use only. Users should interact
    with the LLMShield class rather than calling these functions directly.

Author:
    LLMShield by brainpolo, 2025-2026

"""

# Standard Library Imports
import re
from bisect import bisect_left, bisect_right, insort
from collections.abc import Callable, Iterable, Iterator
from operator import attrgetter
from threading import get_ident

# Local Imports
from .entity_detector import Entity, EntityType
from .matchers.functions import locate_escapes, read_escapes
from .matchers.lists import EN_AMBIGUOUS_NAMES
from .matchers.regex import LETTER
from .name_forms import NameForm, revealing_forms, shorter_forms
from .utils import LABEL_PATTERN, wrap_entity

# The type and number in a placeholder, which the names of one person share
type Label = tuple[EntityType, int]

# Matches all adjoining letters or digits. Values are only found where they
# start and end with a whole token, so "Al" is not found within "Also".
TOKEN_PATTERN = re.compile(rf"{LETTER}+|\d+")
# A link can follow directly on a word, in text from a web page. Only an "h"
# can start one, so the other letters are skipped quickly.
TOKEN_BEFORE_LINK_PATTERN = re.compile(
    rf"{LETTER}(?:[A-Za-gi-z]++|(?!https?:){LETTER})*+|\d+"
)
TOKEN_END_PATTERN = re.compile(
    rf"(?=https?:)|(?:(?<!{LETTER})|(?!{LETTER}))(?:(?<!\d)|(?!\d))"
)

# Characters of a value up to which it is looked for everywhere. For a longer
# one, comparing all of it at every word would take too long.
LONG_VALUE = 1000


def _shared_beginning(a: str, b: str) -> str:
    """Return what two texts both start with."""
    lengths = range(1, min(len(a), len(b)) + 1)
    return a[: bisect_left(lengths, 1, key=lambda n: a[:n] != b[:n])]


class PromptCloaker:
    """Cloaks texts that share an entity map, such as a conversation.

    The names of one person share a number. "Priya Sharma" is <PERSON_0>, so
    "Priya" is <PERSON_0_FIRST> and "Sharma" is <PERSON_0_LAST>.

    A cloaker is not shared between threads, but its entity map can be.
    """

    def __init__(
        self,
        start_delimiter: str,
        end_delimiter: str,
        *,
        entity_map: dict[str, str],
        allowlist: Iterable[str],
        detect_entities: Callable[[str], Iterable[Entity]],
    ) -> None:
        """Prepare to cloak texts with an entity map.

        Args:
            start_delimiter: Opening delimiter for placeholders
            end_delimiter: Closing delimiter for placeholders
            entity_map: Existing placeholders, to which new ones are added
            allowlist: Terms to exclude from cloaking (case-insensitive)
            detect_entities: Function to detect entities with

        """
        self.delimiters = (start_delimiter, end_delimiter)
        self.entity_map = entity_map
        self.allowlist = frozenset(term.lower() for term in allowlist)
        self.detect_entities = detect_entities
        self.thread: int | None = None  # Which it was last used by

        self.allowed: set[str] = set()  # Terms to exclude, as written
        self.types: dict[str, EntityType] = {}  # By value, as are the others
        self.placeholders: dict[str, str] = {}
        self.labels: dict[str, Label] = {}
        # Whom a shorter name can stand for. If "Priya Sharma" is <PERSON_0>,
        # "Priya" has {(PERSON, 0): FIRST}.
        self.owners: dict[str, dict[Label, NameForm]] = {}

        # The values to hide, and also sorted by their first token and what is
        # before it. A phone number such as "+44 20 7946 0958" starts one
        # character before the token "44", so is in index["44"][1].
        self.hidden: set[str] = set()
        self.index: dict[str, dict[int, list[str]]] = {}
        self.longest = 0
        self.long_beginnings: set[str] = set()

        self.next_number = 0
        self.reserved: set[int] = set()  # Numbers that the user wrote

        self.loaded: dict[str, str] = {}  # What is known of the entity map
        self.added = entity_map.copy()  # What is not loaded yet
        self.detected: list[str] = []  # Values that may not get a placeholder
        self._load()

    def _load(self) -> None:
        """Get to know the entries that were added to the entity map."""
        start_delimiter, end_delimiter = self.delimiters
        for placeholder, value in self.added.items():
            # It stays as it is in a text that has been cloaked before, even
            # if "PERSON" is itself a value
            self.placeholders[placeholder] = placeholder
            self._hide(placeholder, EntityType.CONCEPT)
            match = LABEL_PATTERN.fullmatch(
                placeholder.removeprefix(start_delimiter).removesuffix(
                    end_delimiter
                )
            )
            if match and placeholder == value:
                self.reserved.add(int(match[2]))
                continue
            self.placeholders[value] = placeholder
            if match:
                self._add_label(value, (EntityType[match[1]], int(match[2])))
            if value.lower() not in self.allowlist:
                self._hide(value, EntityType.CONCEPT)  # Unless it has a label
                if match:
                    self._hide_shorter(value, EntityType[match[1]])
                    if match[3]:  # "Emma Baker", short for "Emma Baker Ltd"
                        self._hide_shorter(value, EntityType.PERSON)
        self.loaded |= self.added
        self.added = {}
        self.detected = []

    def resume(
        self, entity_map: dict[str, str], allowlist: Iterable[str]
    ) -> bool:
        """Prepare for a separate text with the same entity map, if possible.

        The result is then the same as with a new one, without having to load
        thousands of entries again for each of many texts.

        Args:
            entity_map: Existing placeholders for the text
            allowlist: Terms to exclude from cloaking (case-insensitive)

        Returns:
            Whether it can be used, so if it has the same allowlist and
            thread, nobody else has changed the entity map, and it is not
            still in use or was interrupted

        """
        if (
            self.entity_map is not entity_map
            or self.thread != get_ident()
            or self.allowlist != {term.lower() for term in allowlist}
        ):
            return False
        self.thread = None  # Until it has cloaked the text
        for value in self.detected:
            if value not in self.placeholders:
                self._show(value)
        self._load()
        return self.loaded == entity_map

    def cloak(self, prompt: str) -> str:
        """Replace every entity in a text with its placeholder.

        It takes a single pass, so text that has already been replaced is
        never matched again. Placeholders are numbered in reading order, so
        the same texts always give the same result.
        """
        entities = sorted(
            (
                entity
                for entity in self.detect_entities(prompt)
                if entity.value.lower() not in self.allowlist
            ),
            key=attrgetter("value", "type"),
        )
        for entity in entities:
            self._hide(entity.value, entity.type)
        for entity in entities:
            self._hide_shorter(entity.value, entity.type)

        text = read_escapes(prompt)
        if self.allowlist:
            self._allow_terms(text)
        self.protect_labels(text)

        to_prompt = locate_escapes(prompt)
        pieces = []
        done = 0
        for start, end, kind in self._find_values(text):
            value = text[start:end]
            self.types.setdefault(value, kind)
            pieces += (
                prompt[done : to_prompt(start)],
                self._placeholder_for(value),
            )
            done = to_prompt(end)
        self.thread = get_ident()
        return "".join(pieces) + prompt[done:]

    def _hide(self, value: str, kind: EntityType) -> None:
        """Hide a value from now on, wherever it is."""
        if value in self.hidden:
            return
        if token := TOKEN_BEFORE_LINK_PATTERN.search(value):
            self.detected.append(value)
            self.hidden.add(value)
            self.types.setdefault(value, kind)
            self.longest = max(self.longest, len(value))
            if len(value) > LONG_VALUE:
                self.long_beginnings.add(value[:LONG_VALUE])
            starts = self.index.setdefault(token[0], {})
            insort(starts.setdefault(token.start(), []), value)
            if len(starts) > 1:  # The value that starts first has to be first
                starts = dict(sorted(starts.items(), reverse=True))
                self.index[token[0]] = starts

    def _hide_shorter(self, name: str, kind: EntityType) -> None:
        """Hide the shorter names of a person or organisation too."""
        for shorter in revealing_forms(name, kind):
            if shorter.lower() not in self.allowlist:
                self._hide(shorter, kind)

    def _allow_terms(self, text: str) -> None:
        """Find the terms to exclude, so that no part of them is hidden.

        They are looked for like the values to hide, so "Priya Sharma" is
        preferred over "Priya", but not over "Priya Sharma Ltd". One that
        looks like a placeholder is not excluded, as it would be restored.
        """
        lowered = text.lower()
        for term in self.allowlist:
            if term in lowered and not LABEL_PATTERN.search(term.upper()):
                for match in re.finditer(re.escape(term), text, re.IGNORECASE):
                    if match[0].lower() == term:
                        self.allowed.add(match[0])
                        self._hide(match[0], EntityType.CONCEPT)

    def _show(self, value: str) -> None:
        """Do not hide a value any more."""
        token = TOKEN_BEFORE_LINK_PATTERN.search(value)
        self.index[token[0]][token.start()].remove(value)
        self.hidden.remove(value)
        del self.types[value]

    def protect_labels(self, text: str) -> None:
        """Keep text that looks like a placeholder from being restored.

        If the user writes "<PERSON_3>", or has a column "PERSON_3", no value
        is given that number, and the entity map holds it as its own value,
        for later texts. If a value already has it, "PERSON_3" is hidden like
        any other value.
        """
        for match in LABEL_PATTERN.finditer(text):
            label, number = match[0], int(match[2])
            written = label.join(self.delimiters)
            if (
                number in self.reserved or number >= self.next_number
            ) and self._add_entry(written, written):
                self.reserved.add(number)
            else:
                self._hide(label, EntityType.CONCEPT)

    def _find_values(self, text: str) -> Iterator[tuple[int, int, EntityType]]:
        """Find where the values to hide start and end in a text.

        This includes the values of earlier texts, even where they would not
        be detected again. The longest are preferred, so "Priya Sharma" over
        "Priya". Two that overlap become one with the type of the first, so
        that no part of them is left. An allowed term only prevents that a
        part of it is hidden. The time it takes hardly depends on how many
        values there are.
        """
        found = done = 0
        kind: EntityType | None = None  # Of the latest, if it is not allowed
        index = self.index
        tokens = TOKEN_BEFORE_LINK_PATTERN if "http" in text else TOKEN_PATTERN
        for token in tokens.finditer(text):
            if token[0] not in index:
                continue
            for offset, values in index[token[0]].items():
                start = token.start() - offset
                length = LONG_VALUE
                if (
                    self.long_beginnings
                    and start >= done
                    and text[start : start + length] in self.long_beginnings
                ):
                    length = self.longest
                value = self._find_longest(values, text, start, length)
                end = start + len(value)
                if not value or end <= done:
                    continue
                is_allowed = value in self.allowed
                if start >= done or not kind:
                    if start >= done and kind:
                        yield found, done, kind
                    found = start
                    kind = None if is_allowed else self.types[value]
                elif is_allowed:
                    continue
                done = end
        if kind:
            yield found, done, kind

    @staticmethod
    def _find_longest(
        values: list[str], text: str, start: int, length: int
    ) -> str:
        """Find the longest of some sorted values that is at a position.

        A value that the text goes on with comes before it alphabetically.
        If the last one that does is not it, both have the same beginning, so
        it is looked for again with only that. This takes a few steps, even
        if there are thousands of links that start in the same way.

        Args:
            values: Values in alphabetical order
            text: Text to look in
            start: Position that the value starts at
            length: How long the value can be

        Returns:
            The value, or an empty text if there is none

        """
        rest = text[start : start + length] if start >= 0 else ""
        while place := bisect_right(values, rest):
            value = values[place - 1]
            if not rest.startswith(value):
                rest = _shared_beginning(value, rest)
            elif TOKEN_END_PATTERN.match(text, start + len(value)):
                return value
            else:
                rest = value[:-1]
        return ""

    def _placeholder_for(self, value: str) -> str:
        """Return the placeholder of a value, creating it if needed."""
        if value not in self.placeholders:
            label, form = self._find_owner(value)
            placeholder = wrap_entity(*label, *self.delimiters, form)
            # It can be taken, as "Van Buren" and "Buren" are both a LAST, or
            # by another thread. This never replaces a value.
            while not self._add_entry(placeholder, value):
                label = self._new_label(value)
                placeholder = wrap_entity(*label, *self.delimiters)
            self.placeholders[value] = placeholder
            self._add_label(value, label)
        return self.placeholders[value]

    def _add_entry(self, placeholder: str, value: str) -> bool:
        """Add to the entity map, unless there is another value already."""
        if self.entity_map.setdefault(placeholder, value) != value:
            return False
        self.added[placeholder] = value
        return True

    def _new_label(self, value: str) -> Label:
        """Return a label that is not in use."""
        while self.next_number in self.reserved:
            self.next_number += 1
        self.next_number += 1
        return self.types[value], self.next_number - 1

    def _add_label(self, value: str, label: Label) -> None:
        """Remember the label of a value, and which shorter names it has."""
        kind, number = label
        self.types[value] = kind
        self.labels[value] = label
        self.next_number = max(self.next_number, number + 1)
        for shorter, form in shorter_forms(value, kind).items():
            self.owners.setdefault(shorter, {})[label] = form

    def _find_owner(self, value: str) -> tuple[Label, NameForm | None]:
        """Find whose name a value is.

        Returns:
            Label of that person or organisation, and how the value relates
            to their first name. If they are not known yet, or if it could be
            several of them, the label is new and there is no form.

        """
        kind = self.types[value]
        owners = self.owners.get(value, {})
        # A place is not a person, as in "Paris Hilton flew to Paris". But
        # after "Emma Baker", "Baker" is her and not the town.
        if len(owners) == 1 and (
            kind is not EntityType.PLACE or value.lower() in EN_AMBIGUOUS_NAMES
        ):
            return next(iter(owners.items()))
        if not owners:
            for shorter in shorter_forms(value, kind):
                label = self.labels.get(shorter)
                if label and label[0] is kind and shorter not in self.owners:
                    return label, NameForm.FULL
        return self._new_label(value), None
