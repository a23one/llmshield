"""Property-based tests of what always has to be true.

Description:
    Other modules test single examples. This one states rules that hold for
    any text, such as "what was cloaked is restored exactly", and tries to
    break them with random texts, conversations and streams. The texts are
    made of parts that are hard to tell apart: names, numbers, links, escaped
    characters, and text that looks like a placeholder.

    The random numbers are seeded, so a failure can be repeated. Set
    LLMSHIELD_FUZZ_ROUNDS for more rounds, and LLMSHIELD_FUZZ_SEED for others.

Author:
    LLMShield by brainpolo, 2025-2026
"""

# Standard Library Imports
import copy
import json
import os
import re
import sys
import unittest
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from random import Random
from typing import Any

# Local Imports
from llmshield import LLMShield
from llmshield.cloak_prompt import TOKEN_BEFORE_LINK_PATTERN
from llmshield.entity_detector import (
    Entity,
    EntityConfig,
    EntityType,
    _find_emails,
    _find_in_numbers,
)
from llmshield.matchers.functions import locate_escapes, read_escapes
from llmshield.matchers.regex import (
    CAPITALISED_WORD_PATTERN,
    EMAIL_ADDRESS_PATTERN,
    IP_ADDRESS_PATTERN,
    LETTER,
    LETTER_OR_DIGIT,
    PHONE_NUMBER_PATTERN,
    WORD_PATTERN,
)
from llmshield.uncloak_response import UNSAFE_IN_JSON_PATTERN
from tests.helpers import cloak_with, make_capture_llm

ROUNDS = int(os.getenv("LLMSHIELD_FUZZ_ROUNDS", "400"))
FIRST_SEED = int(os.getenv("LLMSHIELD_FUZZ_SEED", "0"))

# Personal data that is found wherever it is, so may never reach the LLM
SECRETS = (
    "Priya Sharma",
    "Tom O'Brien",
    "José Ruiz",
    "priya.sharma@example.com",
    "+44 20 7946 0958",
    "4111 1111 1111 1111",
    "https://example.com/a?b=1",
    "192.168.10.24",
)
LABELS = (
    "PERSON_{}", "PERSON_{}_FIRST", "PERSON_{}_LAST", "EMAIL_{}", "PLACE_{}",
)  # fmt: skip
PARTS = (
    *SECRETS,
    "Priya", "Sharma", "sharma", "PRIYA", "Mark", "Baker", "Al", "Also",
    "Vincent van Gogh", "Mary-Jane", "Dr. Baker", "Acme Corp", "Acme",
    "Paris", "Jose\u0301", "J\\u006fhn", "Jos\\u00e9 Ruiz", "Ünal", "李雷",
    "7946 0958", "44", "0", "1.10", "2.7182818284", "415 555 0123",
    "4155550123", "https:\\/\\/x.com\\/a", "www.x.com", "http", "a@b.co",
    "user@", "@x.com", "the", "and", "called", "'s", "s", "_", "-", ".",
    ",", ":", "(", ")", "[", "]", "{", "}", "<", ">", "&", "&lt;", "&gt;",
    "&amp;", "\\", "\\\\", "\\n", "\n", "\t", "\r\n", '"', '\\"', "'", "`",
    "*", "/", "\\/", "\\u003c", "\\u003e", "\\u12", "\\ud83d\\ude00", "😀",
    "\u0301", "\u200b", "\xa0", "\0", "PERSON", "PERSON_", "_FIRST", "É",
    "¹", "²", "\x01", "\x0b", "\x1c", "\x7f", "\u3000", "Al Al", "Al Al Al",
    "Al Mark", "Al Mark Al", "Al Mark Baker", "Ji-woo", "Follow-up", "-based",
    "London-based", "al-Assad", "J.", "-", "x://", "ftp:\\/\\/x.com\\/a",
    "postgres://app:pass@db.x.com:5432/x",
)  # fmt: skip
# People and companies with parts that are also ordinary words
NAMES = (
    "Emma Baker", "Mark Stone", "Paris Hilton", "Grace Van Buren",
    "Priya Sharma", "Will Reading", "Acme Corp", "Target Ltd", "Kim Jong-un",
)  # fmt: skip
SIGNED = ("thinking", "reasoning.text", "web_search_result")
KEY_PARTS = ("ID", "CUSTOMER", "_", "_1", "_12", "2", "<", ">", "[[", "A")
SEPARATORS = ("", " ", " ", " ", ", ", "\n")
DELIMITERS = (
    ("<", ">"),
    ("[[", "]]"),
    ("{{", "}}"),
    ("[1:", ":2]"),
    ("$", "*"),
)


def rounds(share: float = 1) -> Iterator[Random]:
    """Yield random number generators, one for each round."""
    for seed in range(FIRST_SEED, FIRST_SEED + max(int(ROUNDS * share), 1)):
        yield Random(seed)


def random_label(random: Random) -> str:
    """Return text that looks like a placeholder, or almost."""
    label = random.choice(LABELS).format(random.choice((0, 1, 2, 3, 12, 999)))
    start, end = random.choice(
        (("<", ">"), ("&lt;", "&gt;"), ("\\u003c", "\\u003e"), ("[[", "]]"),
         ("\\u003C", "\\u003E"),
         ("<", ""), ("", ">"), ("<<", ">>"), ("", ""), ("_", "_"))
    )  # fmt: skip
    return start + label + end


def random_text(random: Random, *, labels: bool = True) -> str:
    """Return a text of up to 14 parts, and now and then any characters."""
    text = ""
    for _ in range(random.randint(1, 14)):
        kind = random.random()
        if kind < 0.1 and labels:  # noqa: PLR2004
            text += random_label(random)
        elif kind < 0.15:  # noqa: PLR2004
            text += chr(random.choice((random.randrange(0x250), 0x660, 0x1C5)))
        else:
            text += random.choice(PARTS)
        text += random.choice(SEPARATORS)
    return text


def random_data(random: Random, depth: int = 0) -> Any:
    """Return a value that JSON can hold, with nested lists and dicts."""
    kind = random.randrange(8 if depth < 3 else 5)  # noqa: PLR2004
    if random.random() < 0.05:  # noqa: PLR2004
        # As the user's own data can have, without being signed by a provider
        return {"type": random.choice(SIGNED), "text": random_text(random)}
    if kind < 4:  # noqa: PLR2004
        return random_text(random)
    if kind == 4:  # noqa: PLR2004
        return random.choice((None, True, 0, 1.5, -20))
    items = [
        random_data(random, depth + 1) for _ in range(random.randint(0, 3))
    ]
    if kind == 5:  # noqa: PLR2004
        return items
    return {random_text(random, labels=False): item for item in items}


def random_shield(random: Random, **kwargs: Any) -> LLMShield:
    """Return a shield with any delimiters and types of entity."""
    config = random.choice(
        (None, None, EntityConfig.enable_all(), EntityConfig.disable_persons())
    )
    return LLMShield(
        *random.choice((DELIMITERS[0], *DELIMITERS)),
        entity_config=config,
        **kwargs,
    )


def split(text: str, random: Random) -> list[str]:
    """Split a text at any positions, also within a placeholder."""
    size = random.choice((1, 3, 10, 50))
    chunks = []
    while text:
        end = random.randint(1, size)
        chunks.append(text[:end])
        text = text[end:]
    return chunks


def read(value: Any) -> Any:
    r"""Read the escaped characters in text, or in all text within a value.

    A name written as "Jos\u00e9" can come back as "José", which is the same
    in JSON. This is the only change that is allowed.
    """
    if isinstance(value, dict):
        return {read(key): read(item) for key, item in value.items()}
    if isinstance(value, list):
        return [read(item) for item in value]
    return read_escapes(value) if isinstance(value, str) else value


class TestRoundTrip(unittest.TestCase):
    """What was cloaked is restored exactly."""

    def assert_restored(self, restored: str, text: str) -> None:
        """Check that a text is the same."""
        if "\\u" in text:
            restored, text = read(restored), read(text)
        self.assertEqual(restored, text)

    def test_text(self):
        """Test any text is restored, and always cloaked in the same way."""
        for random in rounds(4):
            text = random_text(random)
            state = random.getstate()
            shield = random_shield(random)
            with self.subTest(text=text, delimiters=shield.start_delimiter):
                cloaked, entity_map = shield.cloak(text)
                restored = shield.uncloak(cloaked, entity_map)
                self.assert_restored(restored, text)

                self.assertEqual(
                    len(set(entity_map.values())), len(entity_map)
                )
                # So the text is still valid if the LLM writes them into JSON
                self.assertNotRegex(
                    "".join(entity_map.values()), UNSAFE_IN_JSON_PATTERN
                )
                random.setstate(state)
                again = random_shield(random).cloak(text)
                self.assertEqual(again, (cloaked, entity_map))

    def test_texts_that_share_a_map(self):
        """Test earlier texts are restored with the map of a later one."""
        for random in rounds():
            shield, entity_map = random_shield(random), {}
            texts = []
            for _ in range(random.randint(2, 6)):
                text = random_text(random)
                # Text with a known placeholder was cloaked before
                if not any(
                    label.strip("<>[]{}$*:12") in text for label in entity_map
                ):
                    cloaked, entity_map = shield.cloak(text, entity_map)
                    texts.append((text, cloaked))
            for text, cloaked in texts:
                with self.subTest(text=text, cloaked=cloaked, map=entity_map):
                    restored = shield.uncloak(cloaked, entity_map)
                    self.assert_restored(restored, text)

    def test_same_map_or_a_copy(self):
        """Test what is remembered between calls makes no difference."""
        for random in rounds():
            shield, entity_map, calls = random_shield(random), {}, []
            allowlist = random.choices(PARTS, k=random.choice((0, 9)))
            for _ in range(random.randint(2, 7)):
                text, before = random_text(random), entity_map.copy()
                cloaked, _ = shield.cloak(text, entity_map, allowlist)
                calls.append((text, before, (cloaked, entity_map.copy())))
                if entity_map and random.random() < 0.1:  # noqa: PLR2004
                    entity_map.pop(random.choice(list(entity_map)))
            for text, before, result in calls:
                with self.subTest(text=text, map=before, allowlist=allowlist):
                    self.assertEqual(
                        shield.cloak(text, before, allowlist), result
                    )

    def test_separate_calls_hide_what_ask_hides(self):
        """Test a conversation, with one map or with a copy of it each time.

        The type can differ, if a name is a part of a person and a company.
        """
        for random in rounds():
            texts = [
                "".join(
                    random.choice((*NAMES, *" ".join(NAMES).split(), "asked"))
                    + random.choice((", ", ". ", " and ", " | ", "\n"))
                    for _ in range(random.randint(1, 9))
                )
                for _ in range(random.randint(2, 5))
            ]
            llm_func, captured = make_capture_llm()
            shield, entity_map, copied = LLMShield(llm_func=llm_func), {}, {}
            shield.ask(messages=[{"content": text} for text in texts])
            for text, message in zip(texts, captured[0], strict=True):
                expected = re.sub(r"<\w+>", "<>", message["content"])
                with self.subTest(texts=texts, text=text):
                    cloaked, _ = shield.cloak(text, entity_map)
                    self.assertEqual(re.sub(r"<\w+>", "<>", cloaked), expected)
                    cloaked, copied = LLMShield().cloak(text, copied.copy())
                    self.assertEqual(re.sub(r"<\w+>", "<>", cloaked), expected)

    def test_cloaking_twice(self):
        """Test a cloaked text can be cloaked again with its map."""
        for random in rounds():
            text = random_text(random, labels=False)
            shield = random_shield(random)
            cloaked, entity_map = shield.cloak(text)
            with self.subTest(text=text, cloaked=cloaked):
                twice, entity_map = shield.cloak(cloaked, entity_map)
                restored = shield.uncloak(twice, entity_map)
                self.assert_restored(restored, text)

    def test_json(self):
        """Test JSON text stays valid, and keeps its data."""
        for random in rounds(2):
            data = {"data": random_data(random)}
            text = json.dumps(
                data,
                ensure_ascii=random.random() < 0.5,  # noqa: PLR2004
                indent=random.choice((None, 2)),
            )
            if random.random() < 0.3:  # noqa: PLR2004
                text = text.replace("/", "\\/")  # As PHP writes it
            shield = LLMShield()
            with self.subTest(text=text):
                cloaked, entity_map = shield.cloak(text)
                restored = shield.uncloak(cloaked, entity_map)
                self.assertEqual(read(json.loads(restored)), read(data))
                parsed = shield.uncloak(json.loads(cloaked), entity_map)
                if "\\/" not in text:  # This is kept as it is written
                    self.assertEqual(read(parsed), read(data))


class TestReplacement(unittest.TestCase):
    """Everything that is found is hidden, and nothing else."""

    @staticmethod
    def find_slowly(text: str, values: set[str]) -> str:
        """Replace values in the simplest way, one character at a time."""

        def is_edge(i: int) -> bool:
            """Check that a word or number does not go on at a position."""
            before, after = text[i - 1 : i], text[i : i + 1]
            return not any(
                re.fullmatch(kind, before) and re.fullmatch(kind, after)
                for kind in (LETTER, r"\d")
            ) or bool(re.match("https?:", text[i:]))

        hidden = [False] * len(text)
        starts = set()
        for start in range(len(text)):
            longest = max(
                (
                    len(value)
                    for value in values
                    if text.startswith(value, start)
                    and is_edge(start)
                    and is_edge(start + len(value))
                ),
                default=0,
            )
            if longest and not hidden[start]:
                starts.add(start)
            hidden[start : start + longest] = [True] * longest
        return "".join(
            "*" * (i in starts) if hidden[i] else char
            for i, char in enumerate(text)
        )

    def test_same_as_the_simplest_way(self):
        """Test the quick search finds the same as a slow and simple one."""
        for random in rounds(4):
            text = read_escapes(random_text(random, labels=False))
            values = {
                part
                for part in random.choices(PARTS, k=random.randint(1, 8))
                if "\\" not in part and re.search(LETTER_OR_DIGIT, part)
            }
            entities = [Entity(EntityType.URL, value) for value in values]
            with self.subTest(text=text, values=values):
                cloaked, _ = cloak_with(text, entities)
                self.assertEqual(
                    re.sub(r"<URL_\d+>", "*", cloaked),
                    self.find_slowly(text, values),
                )

    def test_nothing_found_stays_visible(self):
        """Test no value that was found is left in the text."""
        for random in rounds(2):
            text = random_text(random)
            shield = random_shield(random)
            cloaked, entity_map = shield.cloak(text)
            rest = read_escapes(cloaked)
            for placeholder in entity_map:
                rest = rest.replace(placeholder, "\0")
            entities = shield._detector.detect_entities(text)
            for value in {entity.value for entity in entities}:
                with self.subTest(text=text, cloaked=cloaked, value=value):
                    self.assertNotRegex(
                        rest,
                        rf"(?<!{LETTER_OR_DIGIT}){re.escape(value)}"
                        rf"(?!{LETTER_OR_DIGIT})",
                    )

    def test_position_of_escapes(self):
        """Test every character is found where it is in the prompt."""
        for random in rounds():
            prompt = random_text(random)
            text, to_prompt = read_escapes(prompt), locate_escapes(prompt)
            with self.subTest(prompt=prompt):
                self.assertEqual(to_prompt(len(text)), len(prompt))
                for i, char in enumerate(text):
                    written = prompt[to_prompt(i) : to_prompt(i + 1)]
                    self.assertEqual(read_escapes(written), char)


class TestDetection(unittest.TestCase):
    """The quick ways to search find the same as the simple ones."""

    def test_same_as_searching_everything(self):
        """Test only looking near digits and "@" misses nothing."""
        numbers = (IP_ADDRESS_PATTERN, PHONE_NUMBER_PATTERN)
        parts = "1 12 0 +44 4111 555 0123 a b é . - ( ) @ @x.co _ ' \n /"
        for random in rounds(4):
            text = random_text(random) + "".join(
                random.choices([*parts.split(" "), " "], k=30)
            )
            searches = [
                (pattern, partial(_find_in_numbers, pattern))
                for pattern in numbers
            ]
            searches.append((EMAIL_ADDRESS_PATTERN, _find_emails))
            for pattern, find in searches:
                with self.subTest(text=text, pattern=pattern.pattern):
                    self.assertEqual(
                        [match.span() for match in find(text)],
                        [match.span() for match in pattern.finditer(text)],
                    )

    def test_words_before_links(self):
        """Test skipping the letters that cannot start a link misses none."""
        simple = re.compile(rf"{LETTER}+?(?=https?:|(?!{LETTER}))|\d+")
        for random in rounds(4):
            text = random_text(random)
            text += "".join(random.choices(["https:", "http", "h", "É"], k=9))
            with self.subTest(text=text):
                self.assertEqual(
                    [m.span() for m in simple.finditer(text)],
                    [
                        m.span()
                        for m in TOKEN_BEFORE_LINK_PATTERN.finditer(text)
                    ],
                )

    def test_capitalised_words(self):
        """Test only looking at capital letters misses no word.

        It also finds the end of a word such as "non-London".
        """
        for random in rounds(4):
            text = random_text(random)
            with self.subTest(text=text):
                found, expected = (
                    {
                        match.span()
                        for match in pattern.finditer(text)
                        if match[0][0].isupper()
                    }
                    for pattern in (CAPITALISED_WORD_PATTERN, WORD_PATTERN)
                )
                self.assertLessEqual(expected, found)
                for start, _ in found - expected:
                    self.assertEqual(text[start - 1], "-")


class TestStreams(unittest.TestCase):
    """A stream gives the same text, however it is split."""

    def test_any_split(self):
        """Test a stream against the whole text, with broken placeholders."""
        for random in rounds(2):
            shield = random_shield(random)
            _, entity_map = shield.cloak(random_text(random))
            pieces = [*entity_map, random_text(random), random_label(random)]
            pieces += [
                shape.replace("0", random.choice(("1", "12", "123456")))
                .replace(
                    "<",
                    random.choice(
                        ("<", "&lt;", "\\u003c", "\\u003C", "", "\\n", "x")
                    ),
                )
                .replace(
                    ">",
                    random.choice(
                        (">", "&gt;", "\\u003e", "\\u003E", "_FIRST>", "")
                    ),
                )
                for shape in entity_map
            ]
            text = "".join(
                piece[: random.choice((99, 99, 99, 3, -1))]
                for piece in random.choices(pieces, k=8)
            )
            if not text:
                continue
            chunks = split(text, random)
            with self.subTest(chunks=chunks, map=entity_map):
                self.assertEqual(
                    "".join(shield.stream_uncloak(chunks, entity_map)),
                    shield.uncloak(text, entity_map),
                )

    def test_keys_that_begin_with_another(self):
        """Test maps made by hand, whose keys can be anything."""
        for random in rounds(2):
            keys = [
                "".join(random.choices(KEY_PARTS, k=random.randint(1, 4)))
                for _ in range(random.randint(1, 5))
            ]
            entity_map = {key: f"[{i}]" for i, key in enumerate(keys)}
            text = "".join(random.choices([*keys, *KEY_PARTS, " "], k=8))
            chunks = split(text, random)
            with self.subTest(chunks=chunks, map=entity_map):
                self.assertEqual(
                    "".join(LLMShield().stream_uncloak(chunks, entity_map)),
                    LLMShield().uncloak(text, entity_map),
                )

    def test_text_is_passed_on_at_once(self):
        """Test only the beginning of a placeholder is held back."""
        for random in rounds():
            text = random_text(random, labels=False)
            shield = LLMShield()
            _, entity_map = shield.cloak("Priya Sharma, Priya, a@example.com")
            stream = shield.stream_uncloak(iter([text, "|"]), entity_map)
            with self.subTest(text=text):
                restored = shield.uncloak(text, entity_map)
                held = restored.removeprefix(next(stream))
                self.assertRegex(
                    held,
                    r"\A(?:[<&\\][\w&;\\]*|[A-Z]+(?:_\w*)?)?\Z|\A.*\|\Z",
                )


class TestConversations(unittest.TestCase):
    """The LLM never sees a secret, and the user always gets it back."""

    @staticmethod
    def random_message(random: Random) -> dict[str, Any]:
        """Return a message in the shape of any provider."""
        text, data = random_text(random), {"to": random_data(random)}
        function = {"name": "send", "arguments": json.dumps(data)}
        shape = random.randrange(7)
        content = [
            text,
            [{"type": "text", "text": text}, {"type": "text", "text": "Hi"}],
            [{"type": "tool_use", "id": "1", "name": "send", "input": data}],
            [{"type": "tool_result", "tool_use_id": "1", "content": text}],
            [{"type": "document", "source": {"type": "text", "data": text}}],
            None,
            [{"function_response": {"name": "send", "response": data}}],
        ][shape]
        message = {"role": "user", "content": content}
        if content is None:
            message["tool_calls"] = [
                {"id": "1", "type": "function", "function": function}
            ]
        return message

    @staticmethod
    def parse(message: dict[str, Any]) -> dict[str, Any]:
        """Parse the arguments of a tool call, and read all text."""
        message = copy.deepcopy(message)
        for tool_call in message.get("tool_calls", ()):
            function = tool_call["function"]
            function["arguments"] = json.loads(function["arguments"])
        return read(message)

    def test_conversation(self):
        """Test a conversation is hidden from the LLM and restored."""
        for random in rounds():
            messages = [
                self.random_message(random)
                for _ in range(random.randint(1, 5))
            ]
            secrets = random.sample(SECRETS, 3)
            messages += [
                {"role": "user", "content": f"It is ({secret})."}
                for secret in secrets
            ]
            before = copy.deepcopy(messages)
            seen = []

            def echo(messages: list, seen: list = seen) -> dict[str, list]:
                """Answer with everything that the LLM was sent."""
                seen += messages
                return {"messages": messages}

            shield = random_shield(random, llm_func=echo)
            with self.subTest(messages=messages):
                answer = shield.ask(messages=messages)["messages"]
                self.assertEqual(messages, before)
                for sent, got in zip(messages, answer, strict=True):
                    self.assertEqual(self.parse(got), self.parse(sent))
                persons = shield.entity_config.is_enabled(EntityType.PERSON)
                for secret in secrets:
                    if persons or secret not in SECRETS[:3]:
                        # Unless it touches another entity
                        self.assertNotRegex(
                            read(str(seen)),
                            rf"(?<![\w>\]}}*]){re.escape(secret)}(?![\w<\[{{$])",
                        )


class TestThreads(unittest.TestCase):
    """Threads never mix up the values of each other."""

    def setUp(self):
        """Switch between threads as often as possible."""
        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        sys.setswitchinterval(1e-6)

    def test_shared_map(self):
        """Test threads that add to one entity map at the same time."""
        with ThreadPoolExecutor(8) as pool:
            for random in rounds(0.25):
                shield, entity_map = LLMShield(), {}
                texts = [
                    f"Zorb{a} Quil{b} wrote <PERSON_{random.randint(8, 30)}>"
                    for a, b in zip(
                        random.sample("abcdefghijkl", 8),
                        random.sample("abcdefghijkl", 8),
                        strict=True,
                    )
                ]

                def cloak(text: str, shield=shield, entity_map=entity_map):
                    """Cloak a text with the shared map, and restore it."""
                    cloaked, _ = shield.cloak(text, entity_map)
                    return cloaked, shield.uncloak(cloaked, entity_map)

                cloaked, restored = zip(*pool.map(cloak, texts), strict=True)
                with self.subTest(texts=texts, cloaked=cloaked):
                    self.assertEqual(list(restored), texts)
                    self.assertEqual(
                        [shield.uncloak(c, entity_map) for c in cloaked], texts
                    )


if __name__ == "__main__":
    unittest.main()
