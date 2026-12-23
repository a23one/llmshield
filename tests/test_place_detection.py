"""Tests for words that are ordinary in one sentence and a name in another.

Description:
    This test module checks that everyday words such as "Is" and "Home" are
    never cloaked, while real places are. Words that can be both, such as
    "Nice" and "Mark", are only names where a capital letter means one.

Test Classes:
    - TestAmbiguousWords: Tests words that are names only in some positions
    - TestDictionaries: Tests the dictionaries are free of everyday words

Author:
    LLMShield by brainpolo, 2025-2026
"""

import unittest

from parameterized import parameterized

from llmshield import LLMShield
from llmshield.cache.entity_cache import get_entity_cache
from llmshield.matchers.lists import (
    EN_AMBIGUOUS_NAMES,
    EN_KNOWN_BEFORE_NAMES,
    EN_MONTHS,
)

EVERYDAY_WORDS = """
is home page may contact than price date list state buy post many since real
center line send national between long index same section power per change
level save college sale start industry cost say friend come never standard
park side key hard energy welcome central log land early basic along speed
cash institute cross tool spring deal happy cut impact strong success normal
likely focus ensure total equal export extra plus promise secret smart net
friday english french okay
"""


INSTRUCTIONS = """
Summarise Summarize Rephrase Paraphrase Reword Proofread Refactor Brainstorm
Categorise Prioritize Transcribe Translate Condense Shorten Redact Optimise
Minimise Maximise Regenerate Reformat Reorganise Restructure Deduplicate Decode
Decrypt Reconcile Troubleshoot Personalise Synthesize Capitalise Apologise
"""


class TestAmbiguousWords(unittest.TestCase):
    """Test the position of a word decides if it is a name."""

    def assert_cloaked(self, text, name, *, expected):
        """Assert that a name is hidden or left alone, and is restored."""
        shield = LLMShield()
        cloaked, entity_map = shield.cloak(text)
        self.assertEqual(name not in cloaked, expected, cloaked)
        self.assertEqual(shield.uncloak(cloaked, entity_map), text)

    @parameterized.expand(
        [
            ("sentence_start", "{} it today", False),
            ("second_sentence", "All good. {} it today", False),
            ("new_line", "All good\n{} it today", False),
            ("bullet", "- {} it today", False),
            ("quoted_sentence", 'it says "{} it today"', False),
            ("label", "{}: 42", False),
            ("says_something", "{} said yes", True),
            ("confirms_something", "{} confirmed it", True),
            ("greeting", "Hi {}, all good?", True),
            ("mid_sentence", "we saw {} today", True),
            ("last_word", "we saw {}", True),
            ("in_a_list", "we saw Paris, {} and Rome", True),
        ]
    )
    def test_ambiguous_names(self, _name, template, expected):
        """Test ambiguous places and organisations in every position."""
        for word in sorted(EN_AMBIGUOUS_NAMES):
            name = word.capitalize()
            with self.subTest(name):
                self.assert_cloaked(
                    template.format(name), name, expected=expected
                )

    @parameterized.expand(
        [
            ("whole_text", "{}", True),
            ("table", "| Name | {} | 5 |", True),
            ("table_start", "|{}|5|", True),
            ("table_without_edges", "Total | {}\n{} | 5", True),
            ("tabs", "{}\tactive\t5", True),
            ("tabs_in_windows", "5\t{}\r\n", True),
            ("csv", "id,{},5", True),
            ("csv_start", "id,city\n{},5", True),
            ("csv_beside_an_email", "id\n{},ann@x.com", True),
            ("field", "City: {}\nAge: 5", True),
            ("field_at_the_end", "Age: 5\nCity: {}", True),
            ("fields_in_a_sentence", "City: {}. Age: 5.", True),
            ("fields_in_a_list", "City: {}, age: 5", True),
            ("setting", "CITY={}", True),
            ("json", '{{"city": "{}", "age": 5}}', True),
            ("json_list", '["{}","x"]', True),
            ("json_in_json", '{{"a": "{{\\"city\\": \\"{}\\"}}"}}', True),
            ("python", "{{'city': '{}'}}", True),
            ("yaml_list", "cities: [{}, x]", True),
            ("html", "<td>{}</td>", True),
            ("json_key", '{{"{}": 5}}', False),
            ("heading", "All good.\n{}\nIt is fine", False),
            ("exclamation", "{}!", False),
            ("progress", 'print("{}...")', False),
            ("reply", "{}, thanks", False),
            ("start_of_a_field", "Note: {} it today", False),
            ("start_of_a_cell", "| {} it today |", False),
        ]
    )
    def test_ambiguous_names_in_a_cell(self, _name, template, expected):
        """Test an ambiguous word that is all there is in a cell or field."""
        for word in sorted(EN_AMBIGUOUS_NAMES):
            name = word.capitalize()
            with self.subTest(name):
                self.assert_cloaked(
                    template.format(name, name), name, expected=expected
                )

    @parameterized.expand([("tab", "{}\tactive"), ("table", "|{} |a|")])
    def test_first_names_in_a_cell(self, _name, template):
        """Test the next cell does not make a first name a word."""
        for name in ("Mark", "Will", "Grace"):
            self.assert_cloaked(template.format(name), name, expected=True)

    @parameterized.expand(
        [
            ("sentence_start", "{} this as done", False),
            ("sentence_start_before_verb", "{} said yes", True),
            ("sentence_start_before_contraction", "{} isn’t in", True),
            ("sentence_start_before_name", "{} and Priya met", True),
            ("sentence_start_before_speech", "{} mentioned it", True),
            ("sentence_start_before_adjective", "{} completed ones", False),
            ("sentence_start_before_word", "{} and Design it", False),
            ("mid_sentence", "please ask {} about it", True),
            ("signature", "Regards,\n{}", True),
            ("greeting_reply", "{}, can you look?", True),
            ("json", '{{"name":"{}","id":1}}', True),
            ("same_name_twice", "ask {0} first. {0} will know", True),
        ]
    )
    def test_first_names_that_are_words(self, _name, template, expected):
        """Test a first name on its own is cloaked unless it is ambiguous."""
        for name in ("Mark", "Will", "Grace", "Rose", "Bill", "Hope"):
            with self.subTest(name):
                self.assert_cloaked(
                    template.format(name), name, expected=expected
                )

    @parameterized.expand(EN_MONTHS)
    def test_months(self, month):
        """Test a month is only a name when it has a surname."""
        month = month.capitalize()
        self.assert_cloaked(f"due in {month} 2025", month, expected=False)
        self.assert_cloaked(f"ask {month} Jones", month, expected=True)

    @parameterized.expand(
        [
            *["London", "Paris", "York", "Chicago", "Leeds", "New York"],
            *["China", "South Korea", "Great Britain", "Myanmar", "Kashmir"],
            *["Bosnia and Herzegovina", "Central African Republic"],
        ]
    )
    def test_places_are_cloaked_in_any_position(self, place):
        """Test places that are not everyday words are always cloaked."""
        for template in ("{} is great", "- {}", "fly to {} now", "City: {}"):
            with self.subTest(template):
                self.assert_cloaked(
                    template.format(place), place, expected=True
                )


class TestNamesOfTownsAndCompanies(unittest.TestCase):
    """Test first names that are also something else, such as a town."""

    @parameterized.expand(["James", "Mary", "Alice", "Tim", "Scott", "JOHN"])
    def test_first_names_are_people(self, name):
        """Test first names are hidden when only people have to be."""
        shield = LLMShield()
        only_people = shield.without_locations().without_organisations()
        for each in (shield, only_people):
            cloaked, _ = each.cloak(f"Hi {name}, thanks")
            self.assertEqual(cloaked, "Hi <PERSON_0>, thanks")

    @parameterized.expand(sorted(EN_KNOWN_BEFORE_NAMES))
    def test_famous_places_and_companies_are_not_people(self, name):
        """Test places and companies that are better known than the name."""
        self.assertTrue(get_entity_cache().is_first_name(name))
        cloaked, _ = LLMShield().cloak(f"we saw {name.capitalize()} today")
        self.assertRegex(cloaked, "^we saw <(PLACE|ORGANISATION)_0> today$")

    @parameterized.expand(["PayPal", "WhatsApp", "LinkedIn", "SpaceX"])
    def test_companies_made_of_ordinary_words(self, name):
        """Test companies are hidden, but not the names in code with them."""
        self.assertEqual(
            LLMShield().cloak(f"we use {name} and {name}Client()")[0],
            f"we use <ORGANISATION_0> and {name}Client()",
        )

    def test_us_states_are_listed(self):
        """Test all states are known places."""
        states = """
        alabama alaska arizona arkansas california colorado connecticut
        delaware florida georgia hawaii idaho illinois indiana iowa kansas
        kentucky louisiana maine maryland massachusetts michigan minnesota
        mississippi missouri montana nebraska nevada ohio oklahoma oregon
        pennsylvania tennessee texas utah vermont virginia washington
        wisconsin wyoming
        """
        two_words = """
        new hampshire,new jersey,new mexico,new york,north carolina,
        north dakota,rhode island,south carolina,south dakota,west virginia
        """
        listed = {
            *states.split(),
            *(state.strip() for state in two_words.split(",")),
        }
        self.assertEqual(len(listed), 50)
        self.assertLessEqual(listed, get_entity_cache().get_all_places())


class TestDictionaries(unittest.TestCase):
    """Test the contents of the place and organisation dictionaries."""

    def test_everyday_words_are_left_out(self):
        """Test everyday words are not listed as places or organisations."""
        cache = get_entity_cache()
        names = cache.get_all_places() | cache.organisations
        self.assertEqual(names & set(EVERYDAY_WORDS.split()), set())

    def test_instructions_are_not_names(self):
        """Test the first word of a prompt still tells what to do."""
        shield = LLMShield()
        for word in INSTRUCTIONS.split():
            prompt = f"{word} this email"
            with self.subTest(word):
                self.assertEqual(shield.cloak(prompt), (prompt, {}))

    @parameterized.expand(
        [
            "Osaka",
            "Hanoi",
            "Kobe",
            "Frankfurt",
            "Gatwick",
            "Lancashire",
            "Queensland",
            "Tibet",
            "USA",
        ]
    )
    def test_cities_that_were_ordinary_words(self, city):
        """Test cities beside a capitalised word, which was all visible."""
        for text in ("Visit {}", "The {} Office", "{}-based", "{} is big"):
            self.assertEqual(
                LLMShield().cloak(text.format(city))[0],
                text.format("<PLACE_0>"),
            )

    def test_cannot_is_not_a_name(self):
        """Test the start of a common error message."""
        for text in ("Cannot read properties of null", "Error: Cannot open"):
            self.assertEqual(LLMShield().cloak(text), (text, {}))

    def test_surnames_are_ordinary_words(self):
        """Test each surname on the list is an ordinary word, or two."""
        cache = get_entity_cache()
        for name in cache.surnames - cache.english_corpus:
            splits = ({name[:i], name[i:]} for i in range(4, len(name) - 3))
            self.assertTrue(any(s <= cache.english_corpus for s in splits))

    def test_ambiguous_names_are_listed(self):
        """Test every ambiguous name is a known place or organisation."""
        cache = get_entity_cache()
        names = cache.get_all_places() | cache.organisations
        self.assertLessEqual(EN_AMBIGUOUS_NAMES, names)
        self.assertLessEqual(EN_AMBIGUOUS_NAMES, cache.english_corpus)


if __name__ == "__main__":
    unittest.main()
