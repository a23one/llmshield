"""Test regex patterns for entity detection.

Description:
    This test module provides comprehensive testing for all regex patterns
    used in entity detection, including email addresses, phone numbers,
    IP addresses, credit cards, and URLs.

Test Classes:
    - TestRegexMatchers: Tests all regex pattern matching

Author: LLMShield by brainpolo, 2025-2026
"""

import re
from time import perf_counter
from unittest import TestCase

from parameterized import parameterized

from llmshield import LLMShield
from llmshield.matchers.functions import locate_escapes, read_escapes
from llmshield.matchers.regex import (
    CALL_PATTERN,
    CREDIT_CARD_PATTERN,
    EMAIL_ADDRESS_PATTERN,
    ESCAPE_PATTERN,
    IDENTIFIER_PATTERN,
    IMPORT_PATTERN,
    IP_ADDRESS_PATTERN,
    PHONE_NUMBER_PATTERN,
    SENTENCE_PATTERN,
    SUFFIX_PATTERN,
    TEXT_IN_CODE_PATTERN,
    URL_PATTERN,
    WORD_PATTERN,
)


class TestRegexMatchers(TestCase):
    """Test suite for regex pattern matching."""

    @parameterized.expand(
        [
            # Valid emails - various formats
            ("standard", "user@domain.com", True),
            ("with_plus", "user+tag@domain.com", True),
            ("with_dots", "first.last@domain.com", True),
            ("subdomain", "user@sub.domain.com", True),
            ("long_tld", "user@domain.museum", True),
            ("numbers_in_local", "user123@domain.com", True),
            ("numbers_in_domain", "user@domain123.com", True),
            ("hyphen_in_domain", "user@my-domain.com", True),
            ("multiple_subdomains", "user@mail.sub.domain.org", True),
            # Single-character locals are RFC-valid (RFC 5321 §4.5.3.1.1)
            ("short_local_alpha", "a@domain.com", True),
            ("short_local_digit", "1@domain.com", True),
            ("short_local_initial", "j@gmail.com", True),
            ("underscore_local", "user_name@domain.com", True),
            ("underscore_at_end", "user_@domain.com", True),
            ("accents", "josé@exämple.de", True),
            ("apostrophe", "o'brien@domain.com", True),
            ("ampersand", "r&d@domain.com", True),
            # Invalid emails
            ("no_at", "userdomain.com", False),
            ("double_at", "user@@domain.com", False),
            ("no_domain", "user@", False),
            ("no_local", "@domain.com", False),
            ("double_dots", "user..name@domain.com", False),
            ("dot_at_start", ".user@domain.com", False),
            ("dot_at_end", "user.@domain.com", False),
            ("space_in_local", "user name@domain.com", False),
            ("space_in_domain", "user@do main.com", False),
            ("no_tld", "user@domain", False),
            ("tld_too_short", "user@domain.c", False),
            ("dot_before_tld", "john.doe@.com", False),
        ]
    )
    def test_email_patterns_comprehensive(
        self, description, email, should_match
    ):
        """Test email pattern with comprehensive examples - parameterized."""
        match = EMAIL_ADDRESS_PATTERN.fullmatch(email)
        if should_match:
            self.assertIsNotNone(match, f"Email should match: {email}")
            self.assertEqual(match.group(), email)
        else:
            self.assertIsNone(match, f"Email should not match: {email}")

    @parameterized.expand(
        [
            # Valid credit cards - different types
            ("visa_16", "4532015112345678", True),
            # 13-digit Visa not supported by current regex
            ("visa_fixed_spaces", "4532\xa00151\xa01234\xa05678", True),
            ("visa_13", "4532015112345", False),
            ("mastercard", "5425233456788790", True),
            ("amex", "347352358990016", True),
            ("discover", "6011000990139424", True),
            ("jcb", "3530111333300000", True),
            ("diners", "30569309025904", True),
            # Invalid credit cards
            ("too_short", "123456789012", False),
            ("too_long", "45320151123456789", False),
            ("letters", "abcdefghijklmnop", False),
            ("mixed_alpha", "4532a15112345678", False),
            ("spaces", "4532 0151 1234 5678", True),
            ("dashes", "4532-0151-1234-5678", True),
            ("mixed_separators", "4532 0151-12345678", True),
            ("double_spaces", "4532  0151  1234  5678", False),
            ("empty", "", False),
            ("all_zeros", "0000000000000000", False),
            ("special_chars", "4532@151#1234$678", False),
        ]
    )
    def test_credit_card_patterns_comprehensive(
        self, description, card, should_match
    ):
        """Test credit card patterns comprehensively - parameterized."""
        match = CREDIT_CARD_PATTERN.search(card)
        if should_match:
            self.assertIsNotNone(match, f"Credit card should match: {card}")
            self.assertEqual(match.group(), card)
        else:
            self.assertIsNone(match, f"Credit card should not match: {card}")

    @parameterized.expand(
        [
            # Valid IP addresses
            ("localhost", "127.0.0.1", True),
            ("private_a", "10.0.0.1", True),
            ("private_b", "172.16.0.1", True),
            ("private_c", "192.168.1.1", True),
            ("public", "8.8.8.8", True),
            ("edge_values", "255.255.255.255", True),
            ("zeros", "0.0.0.0", True),
            ("mixed", "192.168.0.255", True),
            # Invalid IP addresses
            ("out_of_range", "256.1.1.1", False),
            # Regex finds valid IP within invalid string
            ("negative", "-1.1.1.1", True),
            ("too_few_octets", "192.168.1", False),
            # Regex finds valid IP within longer string
            ("too_many_octets", "192.168.1.1.1", True),
            ("letters", "192.168.a.1", False),
            ("empty_octet", "192..1.1", False),
            # Leading zeros might be allowed
            ("leading_zeros", "192.168.001.1", True),
            ("spaces", "192. 168.1.1", False),
            # Regex finds valid IP within string with extra chars
            ("special_chars", "192.168.1.1!", True),
        ]
    )
    def test_ip_address_patterns_comprehensive(
        self, description, ip, should_match
    ):
        """Test IP address patterns comprehensively - parameterized."""
        match = IP_ADDRESS_PATTERN.search(ip)
        if should_match:
            self.assertIsNotNone(match, f"IP address should match: {ip}")
            # For partial matches, just verify a match was found
        else:
            self.assertIsNone(match, f"IP address should not match: {ip}")

    @parameterized.expand(
        [
            # Valid phone numbers - various formats
            ("us_dashes", "123-456-7890", True),
            ("us_parentheses", "(123) 456-7890", True),
            ("us_spaces", "123 456 7890", True),
            ("us_dots", "123.456.7890", True),
            ("international_plus", "+1 123-456-7890", True),
            ("uk_format", "+44 20 7946 0958", True),
            ("long_international", "+44 84491234567", True),
            ("mixed_format", "+1 (123) 456-7890", True),
            ("uk_landline", "020 7946 0958", True),
            ("uk_brackets", "(020) 7946 0958", True),
            ("uk_mobile", "07911 123456", True),
            ("uk_optional_zero", "+44 (0)20 7946 0958", True),
            ("double_zero", "0044 20 7946 0958", True),
            ("french", "06 12 34 56 78", True),
            ("australian", "0412 345 678", True),
            ("german", "030 12345678", True),
            ("indian_mobile", "98765 43210", True),
            ("bare_us", "4155550123", True),
            ("bare_us_country_code", "14155550123", True),
            ("bare_chinese", "13812345678", True),
            ("bare_chinese_country_code", "8613812345678", True),
            ("bare_indian", "9810123456", True),
            # Invalid phone numbers
            ("too_short", "1234567", False),
            ("letters", "phone123456", False),
            ("wrong_grouping", "12-3456-7890", False),
            ("no_area_code", "456-7890", False),
            ("special_chars", "123@456#7890", False),
            ("only_plus", "+", False),
            ("double_plus", "++1 123-456-7890", False),
        ]
    )
    def test_phone_patterns_comprehensive(
        self, description, phone, should_match
    ):
        """Test phone number patterns comprehensively - parameterized."""
        match = PHONE_NUMBER_PATTERN.fullmatch(phone.strip())
        if should_match:
            self.assertIsNotNone(match, f"Phone number should match: {phone}")
            self.assertEqual(match.group().strip(), phone.strip())
        else:
            self.assertIsNone(match, f"Phone number should not match: {phone}")

    @parameterized.expand(
        [
            # Valid URLs
            ("simple_http", "http://example.com", True),
            ("simple_https", "https://example.com", True),
            ("with_path", "https://example.com/path", True),
            ("with_query", "https://example.com/path?query=value", True),
            ("with_fragment", "https://example.com/path#fragment", True),
            # Partial match expected
            ("with_port", "https://example.com:8080", True),
            ("subdomain", "https://sub.example.com", True),
            # Partial match expected
            (
                "complex",
                "https://sub.example.com:8080/path?q=v&x=y#frag",
                True,
            ),
            ("hyphen_domain", "https://my-site.com", True),
            ("numbers_domain", "https://site123.com", True),
            ("password", "https://user:pw@example.com/x", True),
            ("localhost", "http://localhost:8000/x", True),
            ("www", "www.example.com/x", True),
            # Invalid URLs
            ("no_protocol", "example.com", False),
            ("wrong_protocol", "ftp://example.com", False),
            ("missing_colon", "http//example.com", False),
            ("space_in_host", "https://exam ple.com", True),  # The first part
            ("private_host", "https://intranet/people", True),
            ("private_host_with_port", "http://build-1:8080/job?a=b", True),
            ("no_domain", "https://", False),
            # Regex finds valid URL within string with extra chars
            ("invalid_chars", "https://example.com<script>", True),
        ]
    )
    def test_url_patterns_comprehensive(self, description, url, should_match):
        """Test URL pattern with comprehensive examples - parameterized."""
        match = URL_PATTERN.search(url)
        if should_match:
            self.assertIsNotNone(match, f"URL should match: {url}")
            self.assertEqual(match.group(), re.split("[< ]", url)[0])
        else:
            self.assertIsNone(match, f"URL should not match: {url}")


class TestPatternEdges(TestCase):
    """Test where matches end, and text made to be slow."""

    @parameterized.expand(
        [
            ("(see https://a.com/docs).", "https://a.com/docs"),
            ("https://a.com/x?q=1&r=2, then", "https://a.com/x?q=1&r=2"),
            ("https://a.com:8080/x#top!", "https://a.com:8080/x#top"),
            ('{"url":"https://a.com/x"}', "https://a.com/x"),
            ("https://a.com/ is up", "https://a.com/"),
            ("`https://a.com/x`", "https://a.com/x"),
            ("**https://a.com/x**", "https://a.com/x"),
            ("[![x](https://a.com/x)](https://b.com)", "https://a.com/x"),
            ("(see https://a.com/x_(b))", "https://a.com/x_(b)"),
            ("https://a.com/{id}/x}", "https://a.com/{id}/x"),
            (r'"https:\/\/a.com\/x\n"', r"https:\/\/a.com\/x"),
            (r"s/https:\/\/a.com\/x/y/", r"https:\/\/a.com\/x/y/"),
            (r'"https:\\\/\\\/a.com\\\/x\"', r"https:\\\/\\\/a.com\\\/x"),
        ]
    )
    def test_url_ends_before_punctuation(self, text, expected):
        """Test punctuation after a URL is not a part of it."""
        self.assertEqual(URL_PATTERN.search(text).group(), expected)

    @parameterized.expand(
        [
            "HTTPS://A.com/Priya",
            "ftp://files.a.com",
            "postgres://app:s3cr#t/x@db.a.com:5432/x",
            "postgresql+psycopg2://app:s3cret@db/x",
            "mongodb+srv://app:s3cret@a.mongodb.net/x?w=1",
            "redis://:s3cret@cache:6379/0",
            "s3://bucket/priya/cv.pdf",
            "file:///Users/priya/cv.pdf",
            r"wss:\/\/a.com\/priya",
        ]
    )
    def test_links_with_any_scheme(self, link):
        """Test all of a link is hidden, such as the password in it."""
        for text, expected in (
            (f"Use {link}, or https://a.com.", "Use <URL_0>, or <URL_1>."),
            (f'{{"url":"{link}"}}', '{"url":"<URL_0>"}'),
            (f"(see {link})", "(see <URL_0>)"),
            (f"1){link}", "1)<URL_0>"),
            (f"1{link}", "1<URL_0>"),
        ):
            self.assertEqual(LLMShield().cloak(text)[0], expected)

    @parameterized.expand(
        [
            "wss://",
            "a://[b]",
            "(a://)",
            "`a://`",
            "a://, b",
            "a: // b",
            "1://2",
            "x ://y",
        ]
    )
    def test_not_a_link(self, text):
        """Test text that only has a part of a link."""
        self.assertEqual(LLMShield().cloak(text), (text, {}))

    @parameterized.expand(
        [
            ("_priya@a.com_", ["priya@a.com"]),
            ("'priya@a.com'", ["priya@a.com"]),
            ("priya@a.com, tom@a.com.", ["priya@a.com", "tom@a.com"]),
        ]
    )
    def test_emails_within_text(self, text, expected):
        """Test Markdown, quotes and punctuation around an address."""
        self.assertEqual(EMAIL_ADDRESS_PATTERN.findall(text), expected)

    @parameterized.expand(
        [
            "01.02.2024 10:30",
            "05-12-2024 08:15:00",
            "2024-01-05T00:00:00.000000Z",
            "2024-01-15 09:30:00.123456",
            "GB29 0123 4567 8901 2345",
            "ORD-07911 123456",
            "12:07911 123456",
            "logs/07911 123456",
            "v1.02.03",
            "1735689600",
            "1735689600000",
            "9780306406157",
            "2.7182818284",
            "51.50735091234",
            "123\n456\n7890",
            "123\t456\t7890",
            "123    456    7890",
            "25 000 000 000",
        ]
    )
    def test_not_a_phone_number(self, text):
        """Test dates, timestamps, decimals and identifiers."""
        self.assertIsNone(PHONE_NUMBER_PATTERN.search(text))

    @parameterized.expand(
        [
            ("1.+44 20 7946 0958", "+44 20 7946 0958"),
            ("1.2.(415) 555-0123", "(415) 555-0123"),
            ("tel:+44\xa020\xa07946\xa00958;", "+44\xa020\xa07946\xa00958"),
            ("Tel:07911 123456", "07911 123456"),
            ("555/07911 123456", "07911 123456"),
            ("on 020\xa07946\xa00958", "020\xa07946\xa00958"),
        ]
    )
    def test_phone_number_within_text(self, text, expected):
        """Test a number in a list, after a label and with fixed spaces."""
        self.assertEqual(PHONE_NUMBER_PATTERN.search(text)[0], expected)

    def test_time_grows_with_length_only(self):
        """Test no pattern takes quadratic time on hostile text."""
        started = perf_counter()
        units = ("a.", "a_", "1-", "0 ", "+1(", "a-", "www.", "\\")
        code_units = ("A", "A.", "A_", "A.B_", "A\\", "a(", "a ", "'", '"')
        import_units = ("{ ", "a from ", "{ from ", ". ")
        for unit in units + code_units + import_units:
            for pattern in (
                CALL_PATTERN,
                EMAIL_ADDRESS_PATTERN,
                ESCAPE_PATTERN,
                IDENTIFIER_PATTERN,
                IMPORT_PATTERN,
                PHONE_NUMBER_PATTERN,
                SENTENCE_PATTERN,
                SUFFIX_PATTERN,
                TEXT_IN_CODE_PATTERN,
                URL_PATTERN,
            ):
                pattern.findall("import https://" + unit * 50_000)
        self.assertLess(perf_counter() - started, 10)


class TestEscapes(TestCase):
    """Test reading the escaped characters of JSON text."""

    @parameterized.expand(
        [
            ("letter", r"Jos\u00e9", "José"),
            ("encoded_twice", r"Jos\\u00e9", "José"),
            ("line_break", r"a\nb\tc", 'a"b"c'),
            ("emoji", r"\ud83d\ude00", '""'),
            # In JSON, a backslash is written as two
            ("after_backslash", r"C:\\\u00dcnal", r"C:\\Ünal"),
            ("twice_after_backslash", r"C:\\\\\\u00dcnal", r"C:\\\\Ünal"),
            ("other_backslashes", r"\d\/\\Priya", r"\d\/\\Priya"),
        ]
    )
    def test_read_and_locate(self, _name, text, expected):
        """Test each character is read, and found again in the text."""
        self.assertEqual(read_escapes(text), expected)
        to_text = locate_escapes(text)
        parts = [
            text[to_text(i) : to_text(i + 1)] for i in range(len(expected))
        ]
        self.assertEqual("".join(parts), text)
        self.assertEqual("".join(map(read_escapes, parts)), expected)


class TestWordPattern(TestCase):
    """Test splitting text into words."""

    @parameterized.expand(
        [
            ("trailing_comma", "Priya, hi", ["Priya", "hi"]),
            ("brackets", "(Priya)", ["Priya"]),
            ("markdown", "**Priya** _Zed_", ["Priya", "Zed"]),
            ("json", '{"name":"Zed"}', ["name", "Zed"]),
            ("apostrophe", "O'Brien's", ["O'Brien's"]),
            ("hyphen", "Mary-Jane -", ["Mary-Jane"]),
            ("inner_dot", "Amazon.com.", ["Amazon.com"]),
            ("ampersand", "AT&T", ["AT&T"]),
            ("accents", "José Müller", ["José", "Müller"]),
            ("separate_accent", "Bjo\u0308rn", ["Bjo\u0308rn"]),
        ]
    )
    def test_word_pattern(self, _name, text, expected):
        """Test words keep inner punctuation and lose the rest."""
        self.assertEqual(WORD_PATTERN.findall(text), expected)


if __name__ == "__main__":
    import unittest

    unittest.main(verbosity=2)
