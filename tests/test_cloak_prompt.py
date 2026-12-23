"""Test replacement of detected entities with placeholders.

Description:
    This test module covers how detected entities are swapped for
    placeholders, focusing on entities that overlap, repeat, or contain
    special characters. Detection is stubbed where a case needs an exact
    set of entities, and left real for the end-to-end cases.

Test Classes:
    - TestOverlappingEntities: Tests entities sharing the same text
    - TestReplacement: Tests general placeholder replacement
    - TestWrittenPlaceholders: Tests text that looks like a placeholder
    - TestLongTexts: Tests texts that could take very long
    - TestManyTexts: Tests many calls with the same entity map
    - TestRelatedNames: Tests names of the same person or organisation
    - TestEndToEnd: Tests cloaking through LLMShield with real detection

Author:
    LLMShield by brainpolo, 2025-2026
"""

import json
import random
import re
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from itertools import permutations
from time import perf_counter
from unittest.mock import patch

from parameterized import parameterized

from llmshield import LLMShield
from llmshield.cloak_prompt import LONG_VALUE, PromptCloaker
from llmshield.entity_detector import Entity, EntityType
from llmshield.matchers.functions import locate_escapes, read_escapes
from tests.helpers import cloak_with, make_capture_llm

PLACEHOLDER = re.compile(r"<[A-Z_]+_\d+\w*>")


def persons(*names):
    """Create a PERSON entity for each name."""
    return [Entity(EntityType.PERSON, name) for name in names]


class TestOverlappingEntities(unittest.TestCase):
    """Test entities whose values share the same text in the prompt."""

    @parameterized.expand(
        [
            (
                "shorter_after_longer",
                "saw Priya Sharma and then Priya left",
                ["Priya Sharma", "Priya"],
                "saw <PERSON_0> and then <PERSON_0_FIRST> left",
            ),
            (
                "shorter_before_longer",
                "saw Priya and then Priya Sharma left",
                ["Priya Sharma", "Priya"],
                "saw <PERSON_0> and then <PERSON_0_FULL> left",
            ),
            (
                "shorter_at_end_of_longer",
                "saw Priya Sharma and then Sharma left",
                ["Priya Sharma", "Sharma"],
                "saw <PERSON_0> and then <PERSON_0_LAST> left",
            ),
            (
                "shorter_only_inside_longer",
                "saw Priya Sharma leave",
                ["Priya Sharma", "Priya"],
                "saw <PERSON_0> leave",
            ),
            (
                "three_levels_deep",
                "Priya Sharma Volkov, Priya Sharma, Priya",
                ["Priya Sharma Volkov", "Priya Sharma", "Priya"],
                "<PERSON_0>, <PERSON_0_SHORT>, <PERSON_0_FIRST>",
            ),
            (
                "one_word_starts_another",
                "met Zed at the Zedland gate",
                ["Zedland", "Zed"],
                "met <PERSON_0> at the <PERSON_1> gate",
            ),
            (
                "partial_overlap",
                "saw Priya Sharma Volkov leave",
                ["Sharma Volkov", "Priya Sharma"],
                "saw <PERSON_0> leave",
            ),
        ]
    )
    def test_every_detection_order(self, _name, prompt, names, expected):
        """Test the output is correct whatever order entities arrive in."""
        for entities in permutations(persons(*names)):
            with self.subTest(order=[e.value for e in entities]):
                cloaked, entity_map = cloak_with(prompt, entities)
                self.assertEqual(cloaked, expected)
                self.assertEqual(
                    LLMShield().uncloak(cloaked, entity_map), prompt
                )

    def test_random_overlaps_restore_exactly(self):
        """Test random overlapping entities are hidden and restored."""
        rng = random.Random(0)
        words = ["Priya", "Sharma", "Zed", "Zedland", "Ann", "Anna"]
        shield = LLMShield()

        for _ in range(500):
            prompt = " ".join(rng.choices([*words, "saw", "left"], k=8))
            names = {
                " ".join(rng.choices(words, k=rng.randint(1, 3)))
                for _ in range(4)
            }
            cloaked, entity_map = cloak_with(prompt, persons(*names))

            with self.subTest(prompt=prompt, names=names):
                self.assertEqual(shield.uncloak(cloaked, entity_map), prompt)
                visible_text = PLACEHOLDER.sub("|", cloaked)
                for name in names:
                    self.assertNotRegex(visible_text, rf"\b{name}\b")


class TestReplacement(unittest.TestCase):
    """Test general placeholder replacement."""

    @parameterized.expand(
        [
            ("text", "nothing to hide here"),
            ("empty", ""),
        ]
    )
    def test_no_entities_leaves_prompt_unchanged(self, _name, prompt):
        """Test a prompt without entities is returned as is."""
        self.assertEqual(cloak_with(prompt, set()), (prompt, {}))

    def test_fully_allowlisted_prompt_is_unchanged(self):
        """Test a prompt is unchanged when every entity is allowlisted."""
        cloaked, entity_map = cloak_with(
            "saw Priya", persons("Priya"), allowlist=frozenset(["PRIYA"])
        )
        self.assertEqual((cloaked, entity_map), ("saw Priya", {}))

    def test_repeated_value_shares_one_placeholder(self):
        """Test every occurrence of a value gets the same placeholder."""
        cloaked, entity_map = cloak_with(
            "Priya, Priya and Priya", persons("Priya")
        )
        self.assertEqual(cloaked, "<PERSON_0>, <PERSON_0> and <PERSON_0>")
        self.assertEqual(entity_map, {"<PERSON_0>": "Priya"})

    def test_value_detected_as_two_types_is_deterministic(self):
        """Test a value detected as two types gets one stable placeholder."""
        entities = [
            Entity(EntityType.PLACE, "Paris"),
            Entity(EntityType.PERSON, "Paris"),
        ]
        for order in permutations(entities):
            cloaked, entity_map = cloak_with("met Paris", order)
            self.assertEqual(cloaked, "met <PERSON_0>")
            self.assertEqual(entity_map, {"<PERSON_0>": "Paris"})

    @parameterized.expand(
        [
            ("phone", "+1 (415) 555-0123"),
            ("url", "https://x.com/a?b=1&c=(2)|[3]*"),
            ("email", "a.b+c@x.com"),
            ("backslashes", r"C:\1\g<0>"),
        ]
    )
    def test_special_characters_are_literal(self, _name, value):
        """Test regex syntax inside a value is matched literally."""
        prompt = f"use {value} now"
        cloaked, entity_map = cloak_with(prompt, persons(value))
        self.assertEqual(cloaked, "use <PERSON_0> now")
        self.assertEqual(LLMShield().uncloak(cloaked, entity_map), prompt)

    def test_dots_do_not_match_other_characters(self):
        """Test a dot in a value is not treated as a wildcard."""
        cloaked, _ = cloak_with(
            "1.1.1.1 is not 1a1b1c1",
            [Entity(EntityType.IP_ADDRESS, "1.1.1.1")],
        )
        self.assertEqual(cloaked, "<IP_ADDRESS_0> is not 1a1b1c1")

    @parameterized.expand(
        [
            ("brackets", "[[", "]]"),
            ("regex_syntax", "(", "*"),
            ("replacement_syntax", r"\g<0>", r"\1"),
        ]
    )
    def test_delimiters_are_literal(self, _name, start, end):
        """Test special characters in delimiters are inserted as is."""
        cloaked, _ = cloak_with("saw Priya", persons("Priya"), start, end)
        self.assertEqual(cloaked, f"saw {start}PERSON_0{end}")

    def test_value_matching_placeholder_text(self):
        """Test placeholders are never cloaked a second time."""
        prompt = "PERSON saw Priya"
        entities = [
            Entity(EntityType.CONCEPT, "PERSON"),
            *persons("Priya"),
        ]
        for order in permutations(entities):
            cloaked, _ = cloak_with(prompt, order)
            self.assertEqual(cloaked, "<CONCEPT_0> saw <PERSON_1>")

    def test_names_only_match_whole_words(self):
        """Test a name is not replaced inside a longer word."""
        cloaked, _ = cloak_with(
            "ask Al. Also ask Al's team, Al2 and Alan", persons("Al")
        )
        self.assertEqual(
            cloaked,
            "ask <PERSON_0>. Also ask <PERSON_0>'s team, <PERSON_0>2 and Alan",
        )

    @parameterized.expand(
        [
            ("number", EntityType.PHONE, "4155550123", "tel{}x"),
            ("url", EntityType.URL, "https://x.com/a", "see{} now"),
        ]
    )
    def test_other_values_match_next_to_letters(
        self, _name, entity_type, value, template
    ):
        """Test numbers and locators are hidden even inside a word."""
        cloaked, _ = cloak_with(
            template.format(value), [Entity(entity_type, value)]
        )
        self.assertEqual(cloaked, template.format(f"<{entity_type.name}_0>"))

    def test_name_touching_another_entity(self):
        """Test a name is hidden when only an entity separates it."""
        entities = [Entity(EntityType.URL, "https://x.com"), *persons("Priya")]
        cloaked, _ = cloak_with("Priyahttps://x.com", entities)
        self.assertEqual(cloaked, "<PERSON_0><URL_1>")

    @parameterized.expand(
        [
            ("gap_in_the_map", {"<PERSON_1>": "Priya Kohli"}, "for {} and {}"),
            ("text_like_a_placeholder", {}, "is {} or {} the <PERSON_1>?"),
        ]
    )
    def test_taken_numbers_are_skipped(self, _name, known, template):
        """Test a new placeholder never replaces one that is in use."""
        prompt = template.format("Tom Okafor", "Aoife Byrne")
        shield = LLMShield()
        cloaked, entity_map = shield.cloak(prompt, dict(known))
        self.assertLessEqual(known.items(), entity_map.items())
        self.assertIn("Tom Okafor", entity_map.values())
        self.assertIn("Aoife Byrne", entity_map.values())
        self.assertEqual(shield.uncloak(cloaked, entity_map), prompt)

    def test_known_values_are_hidden_without_detection(self):
        """Test values in the entity map are hidden in later messages."""
        cloaked, _ = cloak_with(
            "Mark said so", set(), entity_map={"<PERSON_0>": "Mark"}
        )
        self.assertEqual(cloaked, "<PERSON_0> said so")

    @parameterized.expand(
        [
            ("emma baker", "Emma Baker: Baker"),
            ("baker", "<PERSON_0>: Baker"),
        ]
    )
    def test_allowlisted_name_can_be_shortened(self, allowed, expected):
        """Test the parts of a name that may be sent are not hidden."""
        cloaked, _ = cloak_with(
            "Emma Baker: Baker", persons("Emma Baker"), allowlist=[allowed]
        )
        self.assertEqual(cloaked, expected)

    def test_longest_value_that_ends_with_a_word(self):
        """Test shorter values are tried if a longer one is cut off."""
        values = ("Al", "Al 1", "Al 12", "Al Bo", "Al 123", "Al1")
        cloaked, _ = cloak_with(
            "Al 12, Al 1, Al B, Al Bo, Al 1234, Al12",
            [Entity(EntityType.URL, value) for value in values],
        )
        self.assertEqual(
            cloaked,
            "<URL_0>, <URL_1>, <URL_2> B, <URL_3>, <URL_2> 1234, <URL_2>12",
        )

    @parameterized.expand(
        [(LONG_VALUE - 1,), (LONG_VALUE,), (LONG_VALUE + 1,)]
    )
    def test_long_value(self, length):
        """Test a long value is hidden everywhere, and only all of it."""
        value = "Al " * (length // 3) + "Z" * (length % 3)
        value = value.strip().ljust(length, "Z")
        text = f"{value} and {value}s, {value}, Al, {value[:-1]}."
        cloaked, _ = cloak_with(text, persons(value))
        hidden = "<PERSON_0>"
        self.assertEqual(
            cloaked, f"{hidden} and {value}s, {hidden}, Al, {value[:-1]}."
        )

    def test_type_of_known_value_that_overlaps(self):
        """Test a value that begins with a known name is of the same type."""
        cloaked, _ = cloak_with(
            "van Gogh Tom",
            persons("Gogh Tom"),
            entity_map={"<PLACE_0>": "van Gogh"},
        )
        self.assertEqual(cloaked, "<PLACE_1>")

    def test_known_numbers_only_match_whole_numbers(self):
        """Test a phone number is not found within a longer number."""
        cloaked, _ = cloak_with(
            "4155550123, 94155550123, 41555501230, x4155550123",
            [Entity(EntityType.PHONE, "4155550123")],
        )
        self.assertEqual(
            cloaked, "<PHONE_0>, 94155550123, 41555501230, x<PHONE_0>"
        )

    def test_known_values_can_be_allowlisted(self):
        """Test the allowlist also applies to values in the entity map."""
        cloaked, _ = cloak_with(
            "Mark said so",
            set(),
            entity_map={"<PERSON_0>": "Mark"},
            allowlist=frozenset(["mark"]),
        )
        self.assertEqual(cloaked, "Mark said so")

    def test_existing_placeholders_are_reused(self):
        """Test known values keep their placeholder and new ones follow."""
        cloaked, entity_map = cloak_with(
            "Priya Sharma saw Priya",
            persons("Priya Sharma", "Priya"),
            entity_map={"<PERSON_0>": "Priya"},
        )
        self.assertEqual(cloaked, "<PERSON_0_FULL> saw <PERSON_0>")
        self.assertEqual(
            entity_map,
            {"<PERSON_0>": "Priya", "<PERSON_0_FULL>": "Priya Sharma"},
        )


class TestWrittenPlaceholders(unittest.TestCase):
    """Test text of the user that looks like a placeholder."""

    @parameterized.expand(
        [
            (
                "free_number",
                ["What is <PERSON_0>?", "I am Priya", "<PERSON_0> again"],
                ["What is <PERSON_0>?", "I am <PERSON_1>", "<PERSON_0> again"],
            ),
            (
                "taken_number",
                ["I am Priya", "What is <PERSON_0>?", "Or <EMAIL_0_X>?"],
                [
                    "I am <PERSON_0>",
                    "What is <<CONCEPT_1>>?",
                    "Or <<CONCEPT_2>>?",
                ],
            ),
            (
                "escaped",
                ["Priya: &lt;PERSON_0&gt;", r"\u003cPERSON_1\u003e", "Tom"],
                [
                    "<PERSON_1>: &lt;PERSON_0&gt;",
                    r"\u003c<CONCEPT_2>\u003e",
                    "<PERSON_3>",
                ],
            ),
            (
                "without_delimiters",
                ["020 7946 0958PHONE_0", "PHONE_1 = PHONE_0"],
                ["<PHONE_1>PHONE_0", "<CONCEPT_2> = PHONE_0"],
            ),
            (
                "not_a_placeholder",
                ["Priya: MY_PERSON_0 <PERSON_> <PERSON_1234567890>"],
                ["<PERSON_0>: MY_PERSON_0 <PERSON_> <PERSON_1234567890>"],
            ),
        ]
    )
    def test_conversation(self, _name, messages, expected):
        """Test the LLM sees it, or a placeholder, and the user the same."""
        captured = []

        def echo(messages):
            """Answer with what the LLM was sent."""
            captured.extend(message["content"] for message in messages)
            return list(captured)

        answer = LLMShield(llm_func=echo).ask(
            messages=[{"role": "user", "content": text} for text in messages]
        )
        self.assertEqual(captured, expected)
        self.assertEqual(answer, messages)

    def test_number_stays_taken_in_later_calls(self):
        """Test the entity map holds text that looks like a placeholder."""
        shield = LLMShield()
        entity_map = {}
        texts = ["What is <PERSON_0>?", "I am Priya", "Tom: <EMAIL_9>", "Ann"]
        cloaked = [shield.cloak(text, entity_map)[0] for text in texts]
        self.assertEqual(
            cloaked,
            ["What is <PERSON_0>?", "I am <PERSON_1>",
             "<PERSON_2>: <EMAIL_9>", "<PERSON_3>"],
        )  # fmt: skip
        self.assertEqual(shield.uncloak(cloaked, entity_map), texts)

    def test_allowlist_does_not_apply_to_labels(self):
        """Test text that looks like a placeholder is hidden regardless."""
        shield = LLMShield(llm_func=lambda messages: messages[1]["content"])
        texts = ["I am Priya", "What is <PERSON_0>?"]
        answer = shield.ask(
            messages=[{"role": "user", "content": text} for text in texts],
            allowlist=["PERSON_0", "<PERSON_0>"],
        )
        self.assertEqual(answer, texts[1])

    def test_known_placeholders_are_left_alone(self):
        """Test a text that has been cloaked, with a value like its label."""
        cloaked, _ = cloak_with(
            "<PERSON_1> is a PERSON",
            set(),
            entity_map={"<CONCEPT_0>": "PERSON", "<PERSON_1>": "Priya"},
        )
        self.assertEqual(cloaked, "<PERSON_1> is a <CONCEPT_0>")

    def test_number_taken_by_another_thread(self):
        """Test a value that is added to the map after a cloaker starts."""
        entity_map = {}

        def detect(_text):
            """Add to the map, as another thread can do at any time."""
            entity_map["<PERSON_0>"] = "Tom"
            return persons("Priya")

        cloaker = PromptCloaker(
            "<", ">", entity_map=entity_map, allowlist=(),
            detect_entities=detect,
        )  # fmt: skip
        text = "Priya wrote <PERSON_0>"
        cloaked = cloaker.cloak(text)
        self.assertEqual(entity_map["<PERSON_0>"], "Tom")
        self.assertEqual(LLMShield().uncloak(cloaked, entity_map), text)


class TestLongTexts(unittest.TestCase):
    """Test texts that could take very long, or hold very long values."""

    @parameterized.expand(
        [
            ("repeated_name", "Priya " * 20_000 + ". " + "Priya " * 20_000),
            ("link_in_a_link", ("https://a.com/" * 10_000 + " ") * 2),
            (
                "long_link_and_short_ones",
                f"https://a.com/{'x/' * 50_000} {'https://a.com/b ' * 10_000}",
            ),
            ("almost_repeated_name", "Xq " * 60_000 + "😀"),
            (
                "many_names",
                ". ".join(f"Zorb Qu{'i' * i}l" for i in range(500)),
            ),
            (
                "same_beginning_of_many_lengths",
                " the\n".join("Priya " * i + "Zorb" for i in range(1, 400)),
            ),
            (
                "many_links_that_start_the_same",
                "\n".join(
                    f"https://example.com/articles/{'x' * (i % 90)}{i}"
                    for i in range(10_000)
                ),
            ),
            ("many_labels", " ".join(f"<PERSON_{i}>" for i in range(20_000))),
        ]
    )
    def test_time_and_result(self, _name, text):
        """Test it takes no longer than the length of the text explains."""
        shield = LLMShield()
        started = perf_counter()
        cloaked, entity_map = shield.cloak(text)
        self.assertLess(perf_counter() - started, 5)
        self.assertEqual(shield.uncloak(cloaked, entity_map), text)


class TestManyTexts(unittest.TestCase):
    """Test calls to cloak() that share an entity map, one after another."""

    def setUp(self):
        """Cloak a first text."""
        self.shield = LLMShield()
        _, self.entity_map = self.shield.cloak("Priya Sharma met Raj Zorb.")

    @parameterized.expand(
        [
            ("nothing", lambda entity_map: None),
            ("added", lambda e: e.update({"<PERSON_7>": "Tom Quill"})),
            ("removed", lambda e: e.pop("<PERSON_0>")),
            ("replaced", lambda e: e.update({"<PERSON_0>": "Tom Quill"})),
            ("cleared", lambda e: e.clear()),
        ]
    )
    def test_map_changed_by_its_owner(self, _name, change):
        """Test nothing is remembered that is not in the entity map."""
        change(self.entity_map)
        copied = self.entity_map.copy()
        text = "Sharma, Zorb, quill, Priya Sharma, <PERSON_1> and Tom Quill"
        self.assertEqual(
            self.shield.cloak(text, self.entity_map),
            LLMShield().cloak(text, copied),
        )

    def test_equal_map(self):
        """Test placeholders are added to the map that is given."""
        given = self.entity_map.copy()
        _, returned = self.shield.cloak("Tom Quill", given)
        self.assertIs(returned, given)
        self.assertIn("Tom Quill", given.values())
        self.assertNotIn("Tom Quill", self.entity_map.values())

    def test_thread_with_the_same_context(self):
        """Test threads never use the same cloaker at the same time."""
        with ThreadPoolExecutor(1) as pool:
            for run_in_thread, is_same in ((False, True), (True, False)):
                args = (self.shield._create_cloaker, self.entity_map, None)
                last = self.shield._last_cloaker
                run = copy_context().run
                cloaker = (
                    pool.submit(run, *args).result()
                    if run_in_thread
                    else run(*args)
                )
                self.assertIs(cloaker is last, is_same)

    @parameterized.expand([("nested",), ("interrupted",)])
    def test_call_that_is_not_finished(self, kind):
        """Test a signal, whose handler can use the same map or stop it."""
        calls = []

        def locate(text):
            """Call the handler of a signal once, in the middle of cloak()."""
            if not calls:
                calls.append(text)
                if kind == "interrupted":
                    raise KeyboardInterrupt
                calls.append(self.shield.cloak("Ask Emma.", self.entity_map))
            return locate_escapes(text)

        text = "Quil Zorb met Emma Baker and Baker."
        with patch("llmshield.cloak_prompt.locate_escapes", locate):
            if kind == "interrupted":
                with self.assertRaises(KeyboardInterrupt):
                    self.shield.cloak(text, self.entity_map)
            copied = self.entity_map.copy()
            cloaked, _ = self.shield.cloak(text, self.entity_map)
        self.assertEqual(self.shield.uncloak(cloaked, self.entity_map), text)
        self.assertNotRegex(cloaked, "Quil|Zorb|Emma|Baker")
        if kind == "interrupted":
            self.assertEqual(cloaked, LLMShield().cloak(text, copied)[0])

    def test_no_text(self):
        """Test a message without content, as one with only tool calls."""
        self.assertEqual(
            self.shield.cloak(None, self.entity_map), (None, self.entity_map)
        )
        self.assertEqual(self.shield.cloak(None), (None, {}))

    @parameterized.expand(
        [
            ("surname", "Emma Baker called.", "Baker is back.",
             "<PERSON_0_LAST> is back."),
            ("first_name", "Mark Stone called.", "Mark this for Stone.",
             "<PERSON_0_FIRST> this for <PERSON_0_LAST>."),
            ("company", "Acme Corp called.", "Acme is back.",
             "<ORGANISATION_0_SHORT> is back."),
            ("named_after_a_person", "Emma Baker Ltd paid Emma Baker.",
             "Baker is back.", "<PERSON_1> is back."),
            ("not_a_person", "Kubernetes Pod called.", "Pod is back.",
             "Pod is back."),
        ]
    )  # fmt: skip
    def test_known_names_in_a_later_call(self, _name, first, text, expected):
        """Test separate calls hide the same names as one call of ask()."""
        _, entity_map = self.shield.cloak(first, {})
        for shield, known in (
            (LLMShield(), entity_map.copy()),
            (self.shield, entity_map),
            (self.shield, entity_map),
        ):
            self.assertEqual(shield.cloak(text, known)[0], expected)
            allowed, _ = LLMShield().cloak(text, known.copy(), text.split())
            self.assertEqual(allowed, text)

    def test_known_values_without_a_word(self):
        """Test a map with values that are not looked for."""
        entity_map = {"<PERSON_0>": "!!", "<X>": "?"}
        self.assertEqual(
            self.shield.cloak("Hi !!", entity_map), ("Hi !!", entity_map)
        )

    def test_no_text_is_the_latest_call(self):
        """Test the names of an earlier text are not restored after it."""
        self.shield.cloak(None)
        self.assertEqual(self.shield.uncloak("<PERSON_0>"), "<PERSON_0>")

    def test_other_allowlist(self):
        """Test the allowlist of one call does not apply to the next."""
        text = "Ask Priya Sharma."
        allowed, _ = self.shield.cloak(text, self.entity_map, ["priya sharma"])
        cloaked, _ = self.shield.cloak(text, self.entity_map)
        self.assertEqual((allowed, cloaked), (text, "Ask <PERSON_0>."))

    def test_time(self):
        """Test the entries of the map are not all loaded for every text."""
        started = perf_counter()
        for i in range(3_000):
            text = f"mail{i}@example.com"
            cloaked, _ = self.shield.cloak(text, self.entity_map)
        self.assertLess(perf_counter() - started, 3)
        self.assertEqual(self.entity_map[cloaked], text)


class TestRelatedNames(unittest.TestCase):
    """Test the names of one person or organisation share a number."""

    @parameterized.expand(
        [
            (
                "parts_of_a_name",
                ["Priya Sharma called. Priya left. Mr Sharma agreed."],
                ["<PERSON_0> called. <PERSON_0_FIRST> left. "
                 "Mr <PERSON_0_LAST> agreed."],
            ),
            (
                "full_name_follows",
                ["Hi Priya, are you Priya Sharma?"],
                ["Hi <PERSON_0>, are you <PERSON_0_FULL>?"],
            ),
            (
                "full_name_in_a_later_message",
                ["Hi Priya", "Priya Sharma?", "Ms Sharma", "Priya"],
                ["Hi <PERSON_0>", "<PERSON_0_FULL>?", "Ms <PERSON_0_LAST>",
                 "<PERSON_0>"],
            ),
            (
                "two_people_with_one_first_name",
                ["Priya Sharma met Priya Patel. Priya left."],
                ["<PERSON_0> met <PERSON_1>. <PERSON_2> left."],
            ),
            (
                "second_person_in_a_later_message",
                ["Priya Sharma, Priya", "Priya Patel"],
                ["<PERSON_0>, <PERSON_0_FIRST>", "<PERSON_1>"],
            ),
            (
                "middle_initial",
                ["Grace J. Young, Grace Young and Ms Young"],
                ["<PERSON_0>, <PERSON_0_SHORT> and Ms <PERSON_0_LAST>"],
            ),
            (
                "middle_initial_in_a_later_message",
                ["Ms Young", "Grace Young", "Grace J. Young"],
                ["Ms <PERSON_0>", "<PERSON_0_FULL>", "<PERSON_1>"],
            ),
            (
                "surname_of_two_words",
                ["Vincent van Gogh, Mr van Gogh and Gogh"],
                ["<PERSON_0>, Mr <PERSON_0_LAST> and <PERSON_1>"],
            ),
            (
                "place_with_the_same_name",
                ["Paris Hilton flew to Paris"],
                ["<PERSON_0> flew to <PLACE_1>"],
            ),
            (
                "person_after_a_place_with_the_same_name",
                ["Flew to Paris", "Paris Hilton called"],
                ["Flew to <PLACE_0>", "<PERSON_1> called"],
            ),
            (
                "surname_of_one_letter",
                ["Priya S. chose option S"],
                ["<PERSON_0>. chose option S"],
            ),
            (
                "possessives",
                ["Priya Sharma's car, Priya's car"],
                ["<PERSON_0>'s car, <PERSON_0_FIRST>'s car"],
            ),
            (
                "names_that_are_ordinary_words",
                ["Mark Baker called. Mark said no. Baker left."],
                ["<PERSON_0> called. <PERSON_0_FIRST> said no. "
                 "<PERSON_0_LAST> left."],
            ),
            (
                "words_that_only_look_like_a_name",
                ["Zedland Pod failed. Pod is down."],
                ["<PERSON_0> Pod failed. Pod is down."],
            ),
            (
                "company",
                ["Acme Corp sued. Acme won."],
                ["<ORGANISATION_0> sued. <ORGANISATION_0_SHORT> won."],
            ),
            (
                "company_of_ordinary_words",
                ["Bright Horizons, Inc. We like Bright Horizons."],
                ["<ORGANISATION_0>. We like <ORGANISATION_0_SHORT>."],
            ),
            (
                "name_of_three_words",
                ["Juan Carlos Baker called. Baker left."],
                ["<PERSON_0> called. <PERSON_0_LAST> left."],
            ),
            (
                "very_long_name",
                ["Priya Sharma " * 10 + "saw Priya"],
                ["<PERSON_0> saw <PERSON_1>"],
            ),
            (
                "person_and_company",
                ["Priya Sharma left Sharma Ltd"],
                ["<PERSON_0> left <ORGANISATION_1>"],
            ),
            (
                "links_that_differ_in_case",
                ["https://x.com/A or https://x.com/a"],
                ["<URL_0> or <URL_1>"],
            ),
        ]
    )  # fmt: skip
    def test_conversation(self, _name, messages, expected):
        """Test messages of a conversation, which is also restored."""
        shield = LLMShield()
        entity_map = {}
        cloaked = [shield.cloak(text, entity_map)[0] for text in messages]
        self.assertEqual(cloaked, expected)
        self.assertEqual(shield.uncloak(cloaked, entity_map), messages)

    def test_map_with_other_placeholders(self):
        """Test a map that the shield did not make is still used."""
        cloaked, entity_map = LLMShield().cloak(
            "Priya Sharma and Priya", {"[NAME]": "Priya Sharma"}
        )
        self.assertEqual(cloaked, "[NAME] and <PERSON_0>")
        self.assertEqual(entity_map["<PERSON_0>"], "Priya")


class TestEndToEnd(unittest.TestCase):
    """Test cloaking through LLMShield with real detection."""

    @parameterized.expand(
        [
            (
                "name_inside_full_name",
                "we saw Priya Sharma and then Priya left",
                "we saw <PERSON_0> and then <PERSON_0_FIRST> left",
            ),
            (
                "name_inside_place",
                "we met Zed at the Zedland gate",
                "we met <PERSON_0> at the <PERSON_1> gate",
            ),
            (
                "email_inside_url",
                "see https://x.com/u/ana@x.com and ana@x.com",
                "see <URL_0> and <EMAIL_1>",
            ),
        ]
    )
    def test_overlaps_round_trip(self, _name, prompt, expected):
        """Test overlapping entities are cloaked and restored exactly."""
        shield = LLMShield()
        cloaked, entity_map = shield.cloak(prompt)
        self.assertEqual(cloaked, expected)
        self.assertEqual(shield.uncloak(cloaked, entity_map), prompt)

    @parameterized.expand(
        [
            ("line_break", "Hi team\nPriya Sharma called"),
            ("accents", "José García met Élodie Moreau"),
            ("quotation_marks", "“Priya” met Seán O’Brien"),
            ("email", "Hi\njosé@example.com"),
        ]
    )
    def test_names_in_json_are_cloaked(self, _name, text):
        """Test escaped characters in JSON, also if encoded twice."""
        shield = LLMShield()
        plain, _ = shield.cloak(text)
        for encode in (json.dumps, lambda text: json.dumps(json.dumps(text))):
            data = f"Summarise: {encode(text)}"
            cloaked, entity_map = shield.cloak(data)
            self.assertEqual(cloaked, f"Summarise: {encode(plain)}")
            restored = shield.uncloak(cloaked, entity_map)
            self.assertEqual(read_escapes(restored), read_escapes(data))

    def test_known_values_in_json_are_cloaked(self):
        """Test a value from an earlier message is found when escaped."""
        cloaked, _ = cloak_with(
            r"\nMark and Jos\u00e9",
            set(),
            entity_map={"<P_0>": "Mark", "<P_1>": "José"},
        )
        self.assertEqual(cloaked, r"\n<P_0> and <P_1>")

    def test_conversation_sends_intact_placeholders(self):
        """Test overlaps across turns reach the LLM uncorrupted."""
        llm_func, captured = make_capture_llm()
        LLMShield(llm_func=llm_func).ask(
            messages=[
                {"role": "user", "content": "we saw Priya here"},
                {"role": "assistant", "content": "noted"},
                {"role": "user", "content": "then Priya Sharma and Priya"},
            ]
        )
        self.assertEqual(
            [message["content"] for message in captured[0]],
            [
                "we saw <PERSON_0> here",
                "noted",
                "then <PERSON_0_FULL> and <PERSON_0>",
            ],
        )


if __name__ == "__main__":
    unittest.main()
