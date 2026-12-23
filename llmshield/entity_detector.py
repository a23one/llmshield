"""Entity detection and classification module.

Description:
    This module implements comprehensive entity detection algorithms to
    identify personally identifiable information (PII) and sensitive data in
    text. It uses a multi-layered approach combining regex patterns,
    dictionary lookups, and contextual analysis to accurately detect various
    entity types.

Classes:
    EntityDetector: Main class for detecting entities in text
    Entity: Data class representing a detected entity
    EntityType: Enumeration of supported entity types
    EntityGroup: Grouping of entity types into categories
    EntityConfig: Configuration for selective entity detection

Detection Methods:
    - Regex patterns for structured data (emails, URLs, phone numbers)
    - Dictionary lookups for known entities (cities, countries, organisations)
    - Contextual analysis for proper nouns and person names
    - Heuristic rules for complex entity patterns

Author:
    LLMShield by brainpolo, 2025-2026
"""

# Standard Library Imports
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise

# Local imports
from llmshield.cache.entity_cache import get_entity_cache
from llmshield.matchers.functions import _luhn_check, read_escapes
from llmshield.matchers.lists import (
    EN_AMBIGUOUS_NAMES,
    EN_CODE_NAMES,
    EN_FIRST_PERSON,
    EN_FUNCTION_WORDS,
    EN_KNOWN_BEFORE_NAMES,
    EN_MONTHS,
    EN_NAME_OPENERS,
    EN_NAME_PARTICLES,
    EN_NAME_PREFIXES,
    EN_NAME_SYLLABLES,
    EN_NAME_VERBS,
    EN_ORG_ABBREVIATIONS,
    EN_ORG_COMPONENTS,
    EN_PERSON_INITIALS,
    EN_PLACE_COMPONENTS,
    EN_PUNCTUATION,
    EN_SPEECH_VERBS,
    EN_TITLES,
)
from llmshield.matchers.regex import (
    ANY_URL_PATTERN,
    CALL_PATTERN,
    CAPITALISED_WORD_PATTERN,
    CLASS_PATTERN,
    COMPOUND_PATTERN,
    CONTRACTION_PATTERN,
    CREDIT_CARD_PATTERN,
    DOCUMENT_PATTERN,
    EMAIL_ADDRESS_PATTERN,
    IDENTIFIER_PATTERN,
    IMPORT_PATTERN,
    INITIALS_PATTERN,
    IP_ADDRESS_PATTERN,
    NUMBERS_PATTERN,
    OTHER_SCHEME_PATTERN,
    PARTICLES_PATTERN,
    PHONE_NUMBER_PATTERN,
    POSSESSIVE_PATTERN,
    PREFIX_PATTERN,
    SENTENCE_PATTERN,
    SPACES,
    SUFFIX_PATTERN,
    TEXT_IN_CODE_PATTERN,
    URL_PATTERN,
    WORD_PATTERN,
)

ENT_REPLACEMENT = "\f"  # Ends a word and a cell, but not a line of code

CLAUSE_GAP = " \t,&/"  # What can separate two words of the same clause
# A word that shows that the one before it, such as "Mark", may not be a name.
# "Mark this" is not about a person, but "Mark is" and "Mark and Priya" are.
NEXT_WORD_PATTERN = re.compile(
    rf"[ \t]+(?!(?:{'|'.join(EN_NAME_VERBS)})(?:n['’]t)?\b)"
    r"(?:and[ ](?P<partner>[A-Z]\w+)|\w)"
)
SPEECH_VERB_PATTERN = re.compile(rf"[ \t]+(?:{'|'.join(EN_SPEECH_VERBS)})\b")
# The end of a word such as "London-based", "Follow-up" or "Ji-woo"
LOWER_CASE_PART_PATTERN = re.compile(r"-[a-z]")
DIGIT_PATTERN = re.compile(r"\d")

# What a table cell, a field or a value in JSON, code or HTML starts with
CELL_STARTS = frozenset("|\t:=,;\"'>[")
# What one ends with. Some also end other text, as in "Nice, thanks", so only
# count if there is a start as well.
CELL_END_PATTERN = re.compile(
    r"(?P<text_end>\s*\Z)"
    rf"|[{SPACES}]*(?P<separator>[|\t<\]]|\\*[\"'](?!\s*:)|[,;](?![{SPACES}]))"
    rf"|[{SPACES}]*(?:[\r\n\f}}),;]|\.(?![\w.]))"
)

MAX_KNOWN_WORDS = 5  # Longest place or organisation to look for in a run
MAX_EMAIL_NAME = 64  # Characters before the "@" of an email address
MAX_EMAIL_DOMAIN = 255  # Characters after it
MAX_ACRONYM = 4  # Letters of one, as in "LLM Report" and "HTTPServer"
MIN_CLASS_WORD = 3  # Letters of the "Date" in "JulianDate", not of a "CV"
MAX_TWO_WORDS = 30  # Letters of two words in one, as in "Timesheet"

# Syllables that can end a name, unlike the "in" of "Emma in Paris"
LAST_SYLLABLES = EN_NAME_SYLLABLES - EN_FUNCTION_WORDS

# Tags of listed words (see EntityDetector._tag_word)
LISTED_TAGS = {
    **dict.fromkeys(EN_NAME_PARTICLES, "P"),
    **dict.fromkeys(EN_NAME_OPENERS, "H"),
    **dict.fromkeys(EN_TITLES, "T"),
}

# Finds names in a run of tagged words (see EntityDetector._tag_words). A name
# starts with an unusual word, or a first name with a word after it, and can
# end with one ordinary word, which may be a surname. After a title, any word
# is a name, as is the one after it ("Sergeant Major Baker"). An abbreviation
# only starts one if it may be a surname ("LIU Xiaobo", but not "LLM Report").
NAME_TAGS_PATTERN = re.compile(
    r"(?:(?<!T)T++[IP]*+)?"
    r"(?P<unusual>(?:U|F(?=[UFAISP])|A(?=[UFIP]))"
    r"(?:[UFA]|I(?=[UFASP])|P+(?=[UFAS]))*)[SI]?"
    r"|(?<!T)T++[IP]*+[FOSHA][UFSA]?"
    r"|(?<=H)F"
    r"|Kk+"
    r"|A"
)


class EntityType(StrEnum):
    """Primary classification of entity types."""

    # Proper Nouns
    PERSON = "PERSON"
    ORGANISATION = "ORGANISATION"  # British spelling maintained
    PLACE = "PLACE"
    CONCEPT = "CONCEPT"

    # Numbers
    PHONE = "PHONE"  # Simplified name
    CREDIT_CARD = "CREDIT_CARD"

    # Locators
    EMAIL = "EMAIL"
    URL = "URL"
    IP_ADDRESS = "IP_ADDRESS"

    @classmethod
    def all(cls) -> frozenset["EntityType"]:
        """Return frozenset of all entity types."""
        return frozenset(cls)

    @classmethod
    def default_types(cls) -> frozenset["EntityType"]:
        """Return default entity types for PII detection."""
        return frozenset(
            [
                cls.PERSON,
                cls.ORGANISATION,
                cls.PLACE,
                cls.EMAIL,
                cls.PHONE,
                cls.CREDIT_CARD,
                cls.URL,
                cls.IP_ADDRESS,
            ]
        )

    @classmethod
    def locators(cls) -> frozenset["EntityType"]:
        """Return entity types that are location-based identifiers."""
        return frozenset([cls.EMAIL, cls.IP_ADDRESS, cls.URL])

    @classmethod
    def numbers(cls) -> frozenset["EntityType"]:
        """Return entity types that are numeric identifiers."""
        return frozenset([cls.PHONE, cls.CREDIT_CARD])

    @classmethod
    def proper_nouns(cls) -> frozenset["EntityType"]:
        """Return entity types that are proper nouns."""
        return frozenset(
            [cls.PERSON, cls.PLACE, cls.ORGANISATION, cls.CONCEPT]
        )

    # Legacy compatibility
    PHONE_NUMBER = "PHONE"  # Alias for backward compatibility


class EntityGroup(StrEnum):
    """Groups of related entity types."""

    PNOUN = "PNOUN"
    NUMBER = "NUMBER"
    LOCATOR = "LOCATOR"

    def get_types(self) -> set[EntityType]:
        """Get all entity types belonging to this group."""
        group_map = {
            self.PNOUN: {
                EntityType.PERSON,
                EntityType.ORGANISATION,
                EntityType.PLACE,
                EntityType.CONCEPT,
            },
            self.NUMBER: {EntityType.PHONE, EntityType.CREDIT_CARD},
            self.LOCATOR: {
                EntityType.EMAIL,
                EntityType.URL,
                EntityType.IP_ADDRESS,
            },
        }
        return group_map[self]


@dataclass(frozen=True, slots=True)
class Entity:
    """Represents a detected entity in text."""

    type: EntityType
    value: str

    @property
    def group(self) -> EntityGroup:
        """Get the group this entity belongs to."""
        for group in EntityGroup:
            if self.type in group.get_types():
                return group
        msg = f"Unknown entity type: {self.type}"
        raise ValueError(msg)


class EntityConfig:
    """Configuration for selective entity detection and cloaking."""

    def __init__(self, enabled_types: frozenset[EntityType] | None = None):
        """Initialize entity configuration.

        Args:
            enabled_types: Set of entity types to detect and cloak.
                          If None, default PII types are enabled.

        """
        self.enabled_types = (
            enabled_types
            if enabled_types is not None
            else EntityType.default_types()
        )

    def is_enabled(self, entity_type: EntityType) -> bool:
        """Check if an entity type is enabled for detection."""
        return entity_type in self.enabled_types

    def with_disabled(self, *disabled_types: EntityType) -> "EntityConfig":
        """Create new config with specified types disabled."""
        new_enabled = self.enabled_types - frozenset(disabled_types)
        return EntityConfig(new_enabled)

    def with_enabled(  # skipcq: PYL-R0201
        self, *enabled_types: EntityType
    ) -> "EntityConfig":
        """Create new config with only specified types enabled."""
        return EntityConfig(frozenset(enabled_types))

    @classmethod
    def disable_locations(cls) -> "EntityConfig":
        """Create config with location-based entities disabled."""
        return cls().with_disabled(
            EntityType.PLACE, EntityType.IP_ADDRESS, EntityType.URL
        )

    @classmethod
    def disable_persons(cls) -> "EntityConfig":
        """Create config with person entities disabled."""
        return cls().with_disabled(EntityType.PERSON)

    @classmethod
    def disable_contacts(cls) -> "EntityConfig":
        """Create config with contact information disabled."""
        return cls().with_disabled(EntityType.EMAIL, EntityType.PHONE)

    @classmethod
    def only_financial(cls) -> "EntityConfig":
        """Create config with only financial entities enabled."""
        return cls().with_enabled(EntityType.CREDIT_CARD)

    def without_locations(self) -> "EntityConfig":
        """Disable location-based entities."""
        return self.with_disabled(
            EntityType.PLACE, EntityType.IP_ADDRESS, EntityType.URL
        )

    def without_persons(self) -> "EntityConfig":
        """Disable person entities."""
        return self.with_disabled(EntityType.PERSON)

    def without_contacts(self) -> "EntityConfig":
        """Disable contact information."""
        return self.with_disabled(EntityType.EMAIL, EntityType.PHONE)

    def without_organisations(self) -> "EntityConfig":
        """Disable organisation entities."""
        return self.with_disabled(EntityType.ORGANISATION)

    def without_concepts(self) -> "EntityConfig":
        """Disable concept entities."""
        return self.with_disabled(EntityType.CONCEPT)

    def without_credit_cards(self) -> "EntityConfig":
        """Disable credit card entities."""
        return self.with_disabled(EntityType.CREDIT_CARD)

    def without_emails(self) -> "EntityConfig":
        """Disable email entities."""
        return self.with_disabled(EntityType.EMAIL)

    def without_phones(self) -> "EntityConfig":
        """Disable phone entities."""
        return self.with_disabled(EntityType.PHONE)

    def without_urls(self) -> "EntityConfig":
        """Disable URL entities."""
        return self.with_disabled(EntityType.URL)

    def without_ips(self) -> "EntityConfig":
        """Disable IP address entities."""
        return self.with_disabled(EntityType.IP_ADDRESS)

    def without_places(self) -> "EntityConfig":
        """Disable place entities."""
        return self.with_disabled(EntityType.PLACE)

    def with_all_enabled(self) -> "EntityConfig":  # skipcq: PYL-R0201
        """Enable all entity types."""
        return EntityConfig(EntityType.all())

    def with_only_financial(self) -> "EntityConfig":  # skipcq: PYL-R0201
        """Enable only financial detection."""
        return EntityConfig(frozenset([EntityType.CREDIT_CARD]))

    @classmethod
    def enable_all(cls) -> "EntityConfig":
        """Create config with all entity types enabled."""
        return cls(EntityType.all())


class EntityDetector:
    """Main entity detection system using rule-based and pattern approaches.

    Identifies sensitive information in text using a waterfall approach where
    each detection method is tried in order, and the text is reduced as each
    entity is found. This eliminates potential overlapping entities and
    improves detection accuracy.
    """

    def __init__(self, config: EntityConfig | None = None) -> None:
        """Initialize entity detector with optional selective configuration.

        Args:
            config: Configuration for selective entity detection.
                   If None, all types except CONCEPT are enabled.

        """
        self.config = config or EntityConfig()
        self.cache = get_entity_cache()

    def detect_entities(self, text: str) -> set[Entity]:
        r"""Detect entities using waterfall methodology with filtering.

        Escaped characters, as in JSON text, are read first. So the values
        are as in "José", even where the text has "Jos\u00e9".
        """
        detection_methods = [
            (self._detect_locators, EntityGroup.LOCATOR),
            (self._detect_numbers, EntityGroup.NUMBER),
            (self._detect_proper_nouns, EntityGroup.PNOUN),
        ]

        entities: set[Entity] = set()
        working_text = read_escapes(text)

        for method, group in detection_methods:
            # Skip entire groups if no types are enabled
            group_types = group.get_types()
            if not any(self.config.is_enabled(t) for t in group_types):
                continue

            new_entities, working_text = method(working_text)

            # Filter entities based on configuration
            filtered_entities = {
                entity
                for entity in new_entities
                if self.config.is_enabled(entity.type)
            }
            entities.update(filtered_entities)

        return entities

    def _detect_proper_nouns(self, text: str) -> tuple[set[Entity], str]:
        """Umbrella method for proper noun detection.

        It collects runs of capitalised words from the text, finds the
        candidate proper nouns within each, then classifies them. The text is
        returned unchanged, as no other detection follows.
        """
        identifiers = self._find_identifiers(text)
        candidates = (
            self._classify_proper_noun(p_noun)
            for run in self._collect_proper_nouns(text)
            for p_noun in self._split_run(run)
            if p_noun.lower() not in identifiers
        )
        entities = {
            Entity(type=entity_type, value=value)
            for value, entity_type in filter(None, candidates)
        }
        return entities, text

    def _find_identifiers(self, text: str) -> set[str]:
        """Find the words that code uses, such as the names of classes.

        They are left alone everywhere in the text, so a comment about
        "Purgecss" still refers to the variable "purgecss" for the model.
        Quotes and comments can be about people, so do not count. Nor do
        words with a first name, as in "Priya.Sharma(lead)", unless they are
        clearly the name of a class, as in "new Jasper(" and "JulianDate.now(".
        """
        lines = (
            TEXT_IN_CODE_PATTERN.sub('""', line)
            for line in text.split("\n")
            if "(" in line or "{" in line or ";" in line or "import " in line
        )
        code = [
            *IDENTIFIER_PATTERN.findall(text),
            *filter(self._is_code, lines),
        ]
        identifiers = {word.lower() for word in CLASS_PATTERN.findall(text)}
        for word in WORD_PATTERN.findall("\n".join(code)):
            parts = COMPOUND_PATTERN.split(word)
            if not any(map(self._is_first_name, parts)):
                identifiers.update(part.lower() for part in (word, *parts))
            elif all(map(self._is_class_name, names := word.split("."))):
                identifiers.update(name.lower() for name in (word, *names))
        return identifiers

    def _is_class_name(self, word: str) -> bool:
        """Check if a word in code is not a person, despite a first name.

        A part of it is then an ordinary word that is not a surname, such as
        "Date" in "JulianDate". There is none in "EmmaBaker" or "EmmaCV". A
        method in lower case, such as "new", can be any ordinary word.
        """
        return any(
            len(part) >= MIN_CLASS_WORD
            and self._is_code_word(part)
            and (word.islower() or not self.cache.is_surname(part.lower()))
            for part in COMPOUND_PATTERN.split(word)
        )

    @staticmethod
    def _is_code(line: str) -> bool:
        """Check if a line, without its quotes and comments, is code."""
        line = line.rstrip(" \t\r")
        return (
            line.endswith("{")
            or (line.endswith(";") and " = " in line)
            or IMPORT_PATTERN.match(line) is not None
            or (
                CALL_PATTERN.search(line) is not None
                and SENTENCE_PATTERN.search(line) is None
            )
        )

    def _collect_proper_nouns(self, text: str) -> set[str]:
        """Collect runs of capitalised words, exactly as written in the text.

        Only spaces can join words into a run, so punctuation, tabs and new
        lines always end it. The exceptions are the full stop after a
        title or an initial, as in "Dr. Grace J. Young", the comma in "Acme,
        Inc.", and lower-case words such as the "van" in "Vincent van Gogh".
        Only "London" is collected from "London-based", and nothing from
        "Follow-up", "CVs" or "MAX(price)". Single words that are not used as
        a name are left out too.
        """
        spans: list[tuple[int, int, bool]] = []
        previous = ""

        for match in CAPITALISED_WORD_PATTERN.finditer(text):
            word = match.group()
            start, end = match.span()
            if (
                not word[0].isupper()
                or word.replace("’", "'") in EN_FIRST_PERSON
                or (word[2:].endswith("s") and word[:-1].isupper())
                or (
                    word.lower() in EN_CODE_NAMES
                    and text[end : end + 1] == "("
                )
            ):
                continue
            part = LOWER_CASE_PART_PATTERN.search(word)
            if part and not self._is_hyphenated_name(word):
                word = word[: part.start()]
                end = start + len(word)
                # A single letter is not a name, as in "E-mail" and "A-Za-z"
                if (
                    (word[1:2] in ("", "-") or self._is_ordinary(word))
                    and not self._is_listed(word)
                    and not self._is_listed(f"{previous} {word}")
                ):
                    continue

            gap = text[spans[-1][1] : start] if spans else ""
            if gap.startswith(".") and (
                previous in EN_TITLES or INITIALS_PATTERN.fullmatch(previous)
            ):
                gap = gap[1:]
            if gap.startswith(",") and (
                POSSESSIVE_PATTERN.sub("", word) in EN_ORG_ABBREVIATIONS
            ):
                gap = gap[1:]
            if gap and (
                not gap.strip(SPACES) or PARTICLES_PATTERN.fullmatch(gap)
            ):
                start, _, is_opening = spans.pop()
            else:
                is_opening = self._opens_clause(text, start)
            spans.append((start, end, is_opening))
            previous = word

        return {
            text[start:end]
            for start, end, is_opening in spans
            if not (
                is_opening and self._is_used_as_ordinary_word(text, start, end)
            )
        }

    @staticmethod
    def _opens_clause(text: str, start: int) -> bool:
        """Check that there is no other word before one in the same clause."""
        end = start
        while end and text[end - 1] in CLAUSE_GAP:
            end -= 1
        before = text[end - 1 : end]
        return not (before.isalnum() or "\u0300" <= before <= "\u036f")

    def _is_used_as_ordinary_word(
        self, text: str, start: int, end: int
    ) -> bool:
        """Check if a run that opens a clause is not used as a name.

        Every sentence opens with a capital letter, so an ambiguous word
        says nothing there: "Nice work", "Mark this as done". Elsewhere the
        capital means a name: "fly to Nice", "ask Mark". A first name is
        also one with a verb after it ("Mark is"), another name ("Mark and
        Priya"), or nothing, as in a signature. Any of them is one in a cell
        of its own ("City: Nice"), or if it speaks ("Baker said").
        """
        run = text[start:end]
        if run.lower() in EN_AMBIGUOUS_NAMES:
            is_name = SPEECH_VERB_PATTERN.match(text, end) is not None
        else:
            next_word = NEXT_WORD_PATTERN.match(text, end)
            is_name = (
                next_word is None
                or self._is_first_name(next_word["partner"] or "")
                or self._tag_word(run) != "F"
                or self._is_known(run)
            )
        return not is_name and not self._fills_cell(text, start, end)

    @staticmethod
    def _fills_cell(text: str, start: int, end: int) -> bool:
        """Check if a word is all there is in a table cell, field or text.

        A line of its own does not count, as it can be a heading.
        """
        after = CELL_END_PATTERN.match(text, end)
        if not after:
            return False
        while start and text[start - 1] in SPACES:
            start -= 1
        before = text[start - 1 : start]
        if not before:
            return after.lastgroup is not None
        if before in ("\n", ENT_REPLACEMENT):
            return after.lastgroup == "separator"
        return before in CELL_STARTS

    def _split_run(self, run: str) -> Iterator[str]:
        """Yield the candidate proper nouns within a run of capitalised words.

        Ordinary words before a name are skipped, so "Contact Priya Sharma"
        yields "Priya Sharma". One ordinary word after a name is kept, as
        many surnames are also ordinary words ("Emma Baker"). A possessive
        ends a name, so "Priya's Toyota" yields "Priya" and "Toyota".
        """
        if self._is_known(run) or self._is_known(
            POSSESSIVE_PATTERN.sub("", run)
        ):
            yield run
            return

        words = list(WORD_PATTERN.finditer(run))
        tags = self._tag_words([word.group() for word in words])
        ends = [
            index
            for index, word in enumerate(words[:-1], start=1)
            if POSSESSIVE_PATTERN.search(word.group()) and tags[index] != "k"
        ]
        if ends:
            for start, end in pairwise([0, *ends, len(words)]):
                part = run[words[start].start() : words[end - 1].end()]
                yield from self._split_run(part)
            return
        if tags == "F":
            is_constant = run.isupper() and run.lower() in EN_CODE_NAMES
            if not is_constant and run.lower() not in EN_MONTHS:
                yield run
            return

        for match in NAME_TAGS_PATTERN.finditer(tags):
            start = words[match.start()].start()
            name = run[start : words[match.end() - 1].end()]
            if match["unusual"] is None:
                yield name
                continue
            unusual = run[start : words[match.end("unusual") - 1].end()]
            # "Antwerp Office" is a known place followed by an ordinary word
            is_place_or_organisation = (
                tags[match.start()] != "T"
                and self._is_known(unusual)
                and not self._is_first_name(words[match.start()].group())
            )
            yield unusual if is_place_or_organisation else name

    def _tag_words(self, words: list[str]) -> str:
        """Tag each word of a run by the part it can play in a name.

        The words of a known place or organisation, such as "New York", are
        tagged Kk instead. After another name they are left alone, as they
        may be a surname ("Grace Van Buren"). An ambiguous word is one after
        an initial or a greeting ("J. Baker", "Dear Baker").
        """
        tags = [self._tag_word(word) for word in words]
        for index, (before, word) in enumerate(pairwise(words)):
            if word.lower() in EN_AMBIGUOUS_NAMES and (
                (tags[index] == "I" and before != "A")
                or (tags[index] == "H" and index == 0)
            ):
                tags[index + 1] = "U"
        start = 0
        while start < len(words):
            length = 1
            if start == 0 or tags[start - 1] not in "UFIPT":
                length = self._known_words_at(words, start)
            if length > 1:
                tags[start : start + length] = "K" + "k" * (length - 1)
            start += length
        return "".join(tags)

    def _known_words_at(self, words: list[str], start: int) -> int:
        """Count the words of the longest known name that starts here."""
        longest = min(MAX_KNOWN_WORDS, len(words) - start)
        for length in range(longest, 1, -1):
            if self._is_known(" ".join(words[start : start + length])):
                return length
        return 1

    def _tag_word(self, word: str) -> str:
        """Tag a word by the part it can play in a name.

        T is a title, I is an initial, U is an unusual word and A is one that
        looks like an abbreviation. O is an ordinary word, and S is one that
        can end a name, such as "Baker". F is a first name that is also an
        ordinary word, such as "Mark", so only counts as a name on its own or
        with a word after it. H is a word that introduces a name, such as
        "Hi". P is a lower-case word within a name, such as "van". Words with
        digits (D) are never part of a name, except in that of a document, as
        in "Emma_Baker_2024.pdf".
        """
        if DIGIT_PATTERN.search(word) and not DOCUMENT_PATTERN.search(word):
            return "D"
        if word in LISTED_TAGS:
            return LISTED_TAGS[word]
        if INITIALS_PATTERN.fullmatch(word):
            return "I"
        if self._is_first_name(word):
            return "F" if self._is_ordinary(word) else "U"
        if self._is_ordinary(word):
            return "S" if self._can_end_name(word) else "O"
        is_abbreviation = word.isupper() and len(word) <= MAX_ACRONYM
        return "A" if is_abbreviation else "U"

    def _is_hyphenated_name(self, word: str) -> bool:
        """Check if a word is a first name such as "Ji-woo" or "Jean-luc"."""
        first, *others = word.split("-")
        return not first.isupper() and all(
            part.lower() in EN_NAME_SYLLABLES
            or self._is_first_name(part)
            or not self._is_ordinary(part)
            for part in (first, *others)
        )

    def _is_ordinary(self, word: str) -> bool:
        """Check if a word is in the English corpus, or is made of such words.

        So "Isn't", "Unscoped", "Content-Type", "OrderId" and "Timesheet" are
        ordinary too.
        """
        word = word.replace("’", "'")
        if word.lower().endswith("n't"):
            return True
        word = CONTRACTION_PATTERN.sub("", word)
        return (
            self.cache.is_english_word(word.lower())
            or self.cache.is_english_word(PREFIX_PATTERN.sub("", word.lower()))
            or self._is_ordinary_compound(word)
            or self._is_two_words(word)
            or (
                SUFFIX_PATTERN.search(word.lower()) is not None
                and COMPOUND_PATTERN.search(word) is None
            )
        )

    def _is_two_words(self, word: str) -> bool:
        """Check if a word is made of two others, as in "Timesheet".

        So are "Goodfellow" and "Blackpool", but those are listed.
        """
        if len(word) > MAX_TWO_WORDS or COMPOUND_PATTERN.search(word):
            return False
        word = word.lower()
        is_word = self.cache.is_english_word
        return (
            any(
                is_word(word[:end]) and is_word(word[end:])
                for end in range(4, len(word) - 3)
            )
            and not is_word(word)
            and not self.cache.is_surname(word)
            and not self.cache.is_first_name(word)
            and not self._is_listed(word)
        )

    def _can_end_name(self, word: str) -> bool:
        """Check if an ordinary word can be the last one of a name.

        It is then a surname, as in "Emma Baker", "Emma Price-Jones" and
        "Emma Baker.pdf", or likely to be one, as in "Amy Winehouse". It can
        also be a syllable, as in "Li Na", or the end of the name of a company
        or a place.
        """
        word = CONTRACTION_PATTERN.sub("", word.replace("’", "'"))
        return (
            word in EN_ORG_COMPONENTS
            or word in EN_PLACE_COMPONENTS
            or self._is_two_words(word)
            or all(
                part in LAST_SYLLABLES or self.cache.is_surname(part)
                for part in word.lower().partition(".")[0].split("-")
            )
        )

    def _is_ordinary_compound(self, word: str) -> bool:
        """Check if a word is made of several, as names in code are.

        One ordinary part is enough, as in "Ijk_Boring" and "CgroupLimit". It
        is a name if a part is a first name or the beginning of a surname
        ("MarkBrown", "McKay"), or if every part can be one ("Ji-Woo",
        "Baker-Stone"). So it is if a part is unknown, and joined by a hyphen
        ("Okafor-Hall"), in the name of a document ("Okafor_CV.pdf"), or only
        missing a space ("Dr.Okafor").
        """
        parts = COMPOUND_PATTERN.split(word)
        if len(parts) == 1 or all(
            part.lower() in EN_NAME_SYLLABLES
            or part.lower() in EN_AMBIGUOUS_NAMES
            for part in parts
        ):
            return False
        is_upper = word.isupper()
        unknown = [
            part
            for part in parts
            if not self._is_code_word(part)
            and (is_upper or not part.isupper() or len(part) > MAX_ACRONYM)
        ]
        return not unknown or (
            len(unknown) < len(parts)
            and "-" not in word
            and parts[0] not in ("D", "O")
            and not DOCUMENT_PATTERN.search(word)
            and not (word.count(".") == 1 and word.istitle())
            and not any(map(self._is_name_part, unknown))
        )

    def _is_code_word(self, part: str) -> bool:
        """Check if a part of a word is ordinary, and not that of a name."""
        part = part.lower()
        return (
            len(part) == 1
            or DIGIT_PATTERN.search(part) is not None
            or part in EN_CODE_NAMES
            or part in EN_MONTHS
            or (
                self.cache.is_english_word(part)
                and not self._is_name_part(part)
            )
        )

    def _is_name_part(self, part: str) -> bool:
        """Check if a part of a word is a first name, or begins a surname."""
        return part.lower() in EN_NAME_PREFIXES or self._is_first_name(part)

    def _is_first_name(self, word: str) -> bool:
        """Check if a word is a known first name."""
        word = word.lower().replace("’", "'")
        return self.cache.is_first_name(CONTRACTION_PATTERN.sub("", word))

    def _is_listed(self, p_noun: str) -> bool:
        """Check if a dictionary has an organisation or place."""
        p_noun = p_noun.lower()
        return self.cache.is_organisation(p_noun) or self.cache.is_place(
            p_noun
        )

    def _is_known(self, p_noun: str) -> bool:
        """Check if a proper noun is a known organisation or place."""
        return self._is_organisation(p_noun) or self._is_place(p_noun)

    def _clean_person_name(self, p_noun: str) -> str:
        """Remove any leading honorifics from a person proper noun.

        For example "Dr. John Doe" becomes "John Doe".
        """
        words = list(re.finditer(r"\S+", p_noun))
        for word in words[:-1]:
            if word.group().strip(".,!?;:") not in EN_PERSON_INITIALS:
                return p_noun[word.start() :]
        return p_noun[words[-1].start() :] if words else p_noun

    def _classify_proper_noun(
        self, p_noun: str
    ) -> tuple[str, EntityType] | None:
        """Classify a proper noun into its entity type.

        Returns tuple (value, EntityType) or None if no classification.
        In the PERSON case, if a honorific is detected at the start, it is
        removed. So is the end of a possessive, unless it is a part of the
        name, as in "McDonald's". The value is otherwise unchanged, as it has
        to be found in the prompt again to be cloaked.
        """
        if not p_noun:
            return None

        # A first name on its own is a person, though many are also the name
        # of a town or a company
        is_first_name = self._is_first_name(p_noun)
        if is_first_name or not self._is_known(p_noun):
            p_noun = POSSESSIVE_PATTERN.sub("", p_noun)
        if not is_first_name or p_noun.lower() in EN_KNOWN_BEFORE_NAMES:
            # 1. Check for organisations first.
            if self._is_organisation(p_noun):
                return (p_noun, EntityType.ORGANISATION)

            # 2. Check for places.
            if self._is_place(p_noun):
                return (p_noun, EntityType.PLACE)

            # 3. Check for concepts (all uppercase, single word).
            # Should be checked before persons.
            if self._is_concept(p_noun):
                return (p_noun, EntityType.CONCEPT)

        # 4. Check for persons.
        if self._is_person(p_noun):
            return (self._clean_person_name(p_noun), EntityType.PERSON)

        # 5. Default to None.
        return None

    def _is_concept(self, p_noun: str) -> bool:
        """Check if proper noun is a concept."""
        return (
            all(word.isupper() for word in p_noun.split())
            and len(p_noun.split()) == 1
            and not any(c in p_noun for c in EN_PUNCTUATION)
            and not self.cache.is_english_word(p_noun.lower())
        )

    def _is_organisation(self, p_noun: str) -> bool:
        """Check if proper noun is an organisation.

        It is either in the organisations.txt dictionary, or any name with
        the ending of a company, as in "Bright Horizons Ltd".
        """
        if self.cache.is_organisation(p_noun.lower()):
            return True
        first, *others = p_noun.split()
        return (
            bool(others)
            and others[-1] in EN_ORG_COMPONENTS
            and first not in EN_NAME_OPENERS
            and first.lower() not in EN_FUNCTION_WORDS
        )

    def _is_place(self, p_noun: str) -> bool:
        """Check if proper noun is a place.

        A component such as "Road" needs a name before it, so "Park Road" is
        one but "Road Closure" and "For Wall Street" are not. "St" can also
        come first ("St Mary's"). "LOD" and "MGA" are towns too, but are
        mostly abbreviations.
        """
        if p_noun.isupper() and len(p_noun) < MAX_ACRONYM:
            return p_noun.lower() in self.cache.countries
        first, *others = p_noun.split()
        return self.cache.is_place(p_noun.lower()) or (
            bool(others)
            and first.lower() not in EN_FUNCTION_WORDS
            and (
                first in ("St", "St.")
                or any(word in EN_PLACE_COMPONENTS for word in others)
            )
        )

    def _is_person(self, p_noun: str) -> bool:
        """Check if proper noun is a person.

        Every word must be capitalised. The first must also be an unusual
        word, a first name, or follow a title. So "Emma Baker" and "Dr.
        Baker" are people, but "Baker" alone is not.
        """
        name = self._clean_person_name(p_noun)
        words = [word.strip(".,!?;:") for word in name.split()]
        words = [word for word in words if word]

        if not words:
            return False

        # "King" is a surname in "Mr King", but not in "King Size"
        has_title = WORD_PATTERN.search(p_noun).group() in EN_TITLES
        if words[0] in (EN_TITLES if has_title else EN_PERSON_INITIALS):
            return False

        if not all(
            word[:1].isupper()
            for word in words
            if word not in EN_NAME_PARTICLES
        ):
            return False

        return (
            has_title
            or not self._is_ordinary(words[0])
            or self._is_first_name(words[0])
        )

    def _detect_numbers(self, text: str) -> tuple[set[Entity], str]:
        """Detect numbers in the text.

        Cards come first, as part of one can look like a phone number.
        """
        cards = [*_find_cards(text)]
        text = _cut_out(cards, text)
        phones = [*_find_in_numbers(PHONE_NUMBER_PATTERN, text)]

        entities = {Entity(EntityType.CREDIT_CARD, m.group()) for m in cards}
        entities |= {Entity(EntityType.PHONE, m.group()) for m in phones}
        return entities, _cut_out(phones, text)

    def _detect_locators(self, text: str) -> tuple[set[Entity], str]:
        """Detect locators in the text.

        Each is looked for in the whole text, so an email address inside a
        URL is still found when only URLs are disabled.
        """
        finders = {
            EntityType.URL: _find_urls,
            EntityType.EMAIL: _find_emails,
            EntityType.IP_ADDRESS: lambda text: _find_in_numbers(
                IP_ADDRESS_PATTERN, text
            ),
        }
        entities: set[Entity] = set()
        remaining = text
        for entity_type, find in finders.items():
            matches = [*find(text)]
            if matches:
                entities |= {Entity(entity_type, m.group()) for m in matches}
                if remaining is not text:
                    matches = find(remaining)
                remaining = _cut_out(matches, remaining)
        return entities, remaining


def _find_urls(text: str) -> Iterator[re.Match[str]]:
    """Find URLs, looking for uncommon schemes only if there is one."""
    has_others = OTHER_SCHEME_PATTERN.search(text)
    return (ANY_URL_PATTERN if has_others else URL_PATTERN).finditer(text)


def _find_in_numbers(
    pattern: re.Pattern[str], text: str
) -> Iterator[re.Match[str]]:
    """Find a pattern for numbers, without searching the rest of the text."""
    for run in NUMBERS_PATTERN.finditer(text):
        # A pattern can also depend on the character after a number
        yield from pattern.finditer(text, run.start(), run.end() + 1)


def _find_cards(text: str) -> Iterator[re.Match[str]]:
    """Find card numbers, also directly after another number.

    In "5500 1234 5678 4111 1111 1111 1111", the first 16 digits look like a
    card, but only the last 16 are one.
    """
    for run in NUMBERS_PATTERN.finditer(text):
        start, end = run.span()
        while match := CREDIT_CARD_PATTERN.search(text, start, end + 1):
            if _luhn_check(match.group()):
                yield match
                start = match.end()
            else:
                start = match.start() + 1


def _find_emails(text: str) -> Iterator[re.Match[str]]:
    """Find email addresses, without searching far from an "@"."""
    done = 0
    at = text.find("@")
    while at >= 0:
        match = EMAIL_ADDRESS_PATTERN.search(
            text, max(done, at - MAX_EMAIL_NAME), at + MAX_EMAIL_DOMAIN
        )
        if match and match.start() < at:
            yield match
            done = match.end()
        at = text.find("@", max(done, at + 1))


def _cut_out(matches: Iterable[re.Match[str]], text: str) -> str:
    """Replace what was found, so that it is not a part of anything else."""
    pieces = []
    done = 0
    for match in matches:
        pieces += (text[done : match.start()], ENT_REPLACEMENT)
        done = match.end()
    return "".join(pieces) + text[done:]
