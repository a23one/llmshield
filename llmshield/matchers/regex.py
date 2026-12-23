"""List of regex-based matchers used to detect entities.

Description:
    This module contains compiled regular expression patterns for detecting
    various types of sensitive information including email addresses, credit
    card numbers, IP addresses, URLs, and phone numbers. Each pattern is
    carefully crafted to balance accuracy and performance.

Patterns:
    LETTER: Matches a letter of any alphabet
    LETTER_OR_DIGIT: Matches a letter or digit
    EMAIL_ADDRESS_PATTERN: Matches email addresses
    CREDIT_CARD_PATTERN: Matches credit card numbers (various formats)
    IP_ADDRESS_PATTERN: Matches IPv4 addresses
    URL_PATTERN: Matches HTTP/HTTPS URLs
    OTHER_SCHEME_PATTERN: Matches what shows that a text has other URLs
    ANY_URL_PATTERN: Matches URLs with any scheme
    PHONE_NUMBER_PATTERN: Matches phone numbers (US and international)
    NUMBERS_PATTERN: Matches runs of digits, to search for numbers in
    WORD_PATTERN: Matches single words without surrounding punctuation
    CAPITALISED_WORD_PATTERN: Matches those that can start with a capital
    INITIALS_PATTERN: Matches initials within a name
    SPACES: Characters that can join the words of a name or the parts of a
        number, as opposed to a tab or a new line
    PARTICLES_PATTERN: Matches the lower-case words within a name
    CONTRACTION_PATTERN: Matches the ending of a contraction or possessive
    POSSESSIVE_PATTERN: Matches the ending of a possessive
    PREFIX_PATTERN: Matches the start of words such as "Subpackages"
    SUFFIX_PATTERN: Matches the end of words such as "Neuropsychology"
    COMPOUND_PATTERN: Matches where a word made of several can be split
    DOCUMENT_PATTERN: Matches the ending of a document, such as ".pdf"
    CLASS_PATTERN: Matches classes by code that no sentence has
    IDENTIFIER_PATTERN: Matches classes and functions used in code
    CALL_PATTERN: Finds a call of a function, or the start of a class
    IMPORT_PATTERN: Matches a line of code that imports names
    SENTENCE_PATTERN: Finds what a line of code does not have
    TEXT_IN_CODE_PATTERN: Matches quotes and comments in a line of code
    ESCAPE_PATTERN: Matches escaped characters in JSON text

Author:
    LLMShield by brainpolo, 2025-2026
"""

import re

from .lists import EN_NAME_PARTICLES

# * LETTERS
# --------------------------------------------------------------------------
# A superscript digit is the number of a footnote, as in "Priya Sharma²", so
# is not a part of a word
LETTER = r"[^\W\d_²³¹⁰⁴-⁹]"
LETTER_OR_DIGIT = r"[^\W_²³¹⁰⁴-⁹]"

# * SPACES
# --------------------------------------------------------------------------
# Characters that can join the words of a name or the parts of a number. Tabs
# and new lines are not, as those separate the cells of a table or a list.
SPACES = " \xa0\u2009\u202f"

# * EMAIL
# --------------------------------------------------------------------------
# Matches email addresses like:
# - john.doe@example.com
# - user+tag@domain.co.uk
# - first.last@subdomain.company.org
# - josé.o'brien@example.com
# - priya@example.com   (from "_priya@example.com_")
EMAIL_ADDRESS_PATTERN = re.compile(
    r"(?<![^\W_])[^\W_]"  # Start with a letter or digit
    # Rest of the local part, of at most 64 characters in total. A dot has to
    # be followed by another character.
    r"(?:[\w+'’&-]|\.(?![.@])){0,63}"
    r"@"
    r"(?:[^\W_][\w-]*\.)+"  # Domain parts
    r"[^\W\d_]{2,}",  # TLD
)

# * CREDIT CARD
# --------------------------------------------------------------------------
# Matches credit card numbers like:
# - 4532015112345678    (Visa)
# - 4532 0151 1234 5678 (Visa with spaces)
# - 5425-2334-5678-8790 (Mastercard with dashes)
# - 347352358990016     (American Express)
# - 3530111333300000    (JCB)
# - 6011000990139424    (Discover)
CREDIT_CARD_PATTERN = re.compile(
    r"\b(?:"
    r"(?:4[0-9]{3}"  # Visa
    # Mastercard
    r"|5[1-5][0-9]{2}|222[1-9]|22[3-9][0-9]|2[3-6][0-9]{2}|27[01][0-9]|2720"
    r"|6011|65[0-9]{2}"  # Discover
    r"|35[0-9]{2}"  # JCB
    rf")(?:[{SPACES}-]?[0-9]{{4}}){{3}}"
    # American Express
    rf"|3[47][0-9]{{2}}[{SPACES}-]?[0-9]{{6}}[{SPACES}-]?[0-9]{{5}}"
    # Diners Club
    rf"|3(?:0[0-5]|[68][0-9])[0-9][{SPACES}-]?[0-9]{{6}}[{SPACES}-]?[0-9]{{4}}"
    r"|(?:2131|1800)[0-9]{11}"  # JCB 15 digits
    r")\b",
)

# * IP ADDRESS
# --------------------------------------------------------------------------
# Matches IPv4 addresses like:
# - 192.168.1.1
# - 10.0.0.0
# - 172.16.254.1
# - 256.1.2.3 (invalid, won't match)
IP_ADDRESS_PATTERN = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4][0-9]|[0-1]?[0-9][0-9]?)\.){3}"
    r"(?:25[0-5]|2[0-4][0-9]|[0-1]?[0-9][0-9]?)\b",
)

# * URL
# --------------------------------------------------------------------------
# Matches URLs like:
# - https://example.com
# - http://subdomain.example.com/path
# - https://my-site.org/path?query=value
# - http://domain.anything/path#fragment
# - https://example.com:8080?query=value
# - https://en.wikipedia.org/wiki/Mercury_(planet)
# - https://user:password@example.com
# - http://localhost:8000
# - https://intranet/people
# - www.example.com
# - https:\/\/example.com\/path   (in code, and in JSON written by PHP)
# Quotes, angle brackets, backticks, backslashes and control characters are not
# valid in a URL, and end one inside JSON, HTML or Markdown, unless a slash is
# escaped. Punctuation at the end belongs to the sentence, as does a bracket
# that was not opened, as in "(see https://example.com/docs)."
_URL_CHARACTER = r"[^\s\x00-\x1f\"<>`\\(){}]"
_URL_REST = (
    rf"(?:{_URL_CHARACTER}|\\+/"
    rf"|\({_URL_CHARACTER}*\)|\{{{_URL_CHARACTER}*\}}|[({{])*"
    r"(?<![.,;:!?'\]*({])"
)
URL_PATTERN = re.compile(
    r"(?:https?:(?:\\*/){2}"  # Protocol
    r"(?:[^\s\x00-\x1f/?#@\"<>\\]+@)?"  # User and password (optional)
    r"[\w-]+"  # Name of a host, which can be all of it in a private network
    # Or a common beginning without a protocol
    r"|www\.(?<![\w.@-]www\.)[\w-]+\.[\w-]+)"
    r"(?:\.[\w-]+)*"  # Rest of the domain name
    r"(?::\d+)?"  # Port (optional)
    # Path, query or fragment (optional)
    rf"(?:(?:\\*/|[?#]){_URL_REST})?",
)

# Matches URLs with any scheme, which often hold a password:
# - postgres://user:password@example.com:5432/customers
# - ftp://files.example.com
# - HTTPS://EXAMPLE.COM
# These are rare, so are only looked for if a text has one. No bracket can
# follow the scheme, as a placeholder can start with one.
OTHER_SCHEME_PATTERN = re.compile(r":(?<!http:)(?<!https:)(?:\\*/){2}")
ANY_URL_PATTERN = re.compile(
    rf"{URL_PATTERN.pattern}"
    rf"|(?<!{LETTER})[A-Za-z][A-Za-z\d+.-]{{0,30}}+(?<!http)(?<!https)"
    rf":(?:\\*/){{2}}(?=[\w:/\\]){_URL_REST}"
)

# * PHONE NUMBER
# --------------------------------------------------------------------------
# Matches various phone number formats including:
# - US styles like "123-456-7890", "(123) 456-7890"
# - International numbers like "+44 (0)20 7946 0958", "0044 20 7946 0958"
# - Local numbers with a country code like "+1-555-0123"
# - National numbers like "020 7946 0958", "06 12 34 56 78", "98765 43210"
# Up to three separators are allowed between its parts.
_GAP = f"[-.{SPACES}]{{0,3}}"
PHONE_NUMBER_PATTERN = re.compile(
    r"(?<!\d)"  # Negative lookbehind: ensure no digit immediately precedes.
    # Not a decimal, an ISBN or a timestamp such as "1735689600". No phone
    # number is written as 10, 12 or 13 digits that start with 1.
    r"(?:(?=[+(])|(?<!\d\.))(?!\d{1,3}\.\d{10})"
    r"(?!(?:97[89]\d{10}|1(?:\d{9}|\d{11,12}))(?!\d))"
    r"("  # Capture the entire phone number.
    rf"(?:(?:\+?\d{{1,3}}{_GAP})?"  # Optional country code with '+'
    rf"(?:\(?\d{{3}}\)?{_GAP}\d{{3}}{_GAP}\d{{4}}))"  # US/strict format: 3-3-4
    # (area code may be parenthesized).
    r"|"  # OR
    rf"(?:\+\d{{1,3}}{_GAP}(?:\(\d{{1,4}}\){_GAP})?"  # International format
    rf"(?:\d{_GAP}){{6,14}}\d)"  # and at least 8 digits.
    r"|"  # OR a national format, unless it continues a decimal or identifier
    r"(?<!\w)(?<!\w[-.])(?<!\d:)(?<![^\W\d]/)(?!000)(?:"
    # A leading zero, then 8 to 13 digits in groups of two or more. A date
    # and time, such as "01.02.2024 10:30", is not a phone number.
    r"(?!\d\d[-.]\d\d[-.]\d{4}\b)"
    rf"(?=\(?0(?:[-.{SPACES})]{{0,2}}\d){{8,13}}(?![-.{SPACES}]?\d))"
    rf"\(?0\d{{1,4}}(?:\)[{SPACES}]?|[-.{SPACES}])?"
    rf"\d{{2,}}(?:[-.{SPACES}]\d{{2,}})*"
    rf"|[6-9]\d{{4}}[-{SPACES}]\d{{5}}"  # Indian mobile numbers
    r"))"
    r"(?!\d)",  # Negative lookahead: ensure no digit immediately follows.
)

# * NUMBERS
# --------------------------------------------------------------------------
# Matches runs of digits and what can separate them. These hold every phone
# number, card number and IP address, and are much quicker to find.
NUMBERS_PATTERN = re.compile(rf"[+(\d][-+.()\d{SPACES}]{{6,}}")

# * WORD
# --------------------------------------------------------------------------
# Matches single words, keeping punctuation only where it joins two parts:
# - Priya      (from "Priya," or "(Priya)")
# - O'Brien
# - Mary-Jane
# - Amazon.com
# An accent can be a separate character that follows its letter.
_WORD_REST = (
    rf"{LETTER_OR_DIGIT}*"
    rf"(?:[\u0300-\u036f]{LETTER_OR_DIGIT}*|[.&'’_-]{LETTER_OR_DIGIT}+)*"
)
WORD_PATTERN = re.compile(rf"{LETTER_OR_DIGIT}{_WORD_REST}")

# The same, for words that can start with a capital letter. It skips those that
# start with a digit or with "a" to "z", so is much quicker. For that, the
# first letter has to be a single set of characters, which is LETTER without
# "a" to "z". The conditions check that it does not continue a word: directly,
# after an accent, or after a character that joins two parts. A hyphen after a
# lower-case word does not, as in "al-Assad" and "non-London".
_ACCENT = rf"(?:{LETTER_OR_DIGIT}|[\u0300-\u036f])[\u0300-\u036f]"
CAPITALISED_WORD_PATTERN = re.compile(
    r"[^\W\d_²³¹⁰⁴-⁹a-z]"
    rf"(?<!{LETTER_OR_DIGIT}.)(?<!{_ACCENT}.)"
    rf"(?<!{LETTER_OR_DIGIT}[.&'’_].)(?<!{_ACCENT}[.&'’_].)"
    rf"{_WORD_REST}"
)

# * INITIALS
# --------------------------------------------------------------------------
# Matches initials like "J" and "J.R" (from "Grace J. Young")
INITIALS_PATTERN = re.compile(rf"{LETTER}(?:\.{LETTER})*")

# * PARTICLES
# --------------------------------------------------------------------------
# Matches what is between the capitalised words of names like "Vincent van
# Gogh", "Juan de la Cruz" and "Rio de Janeiro"
PARTICLES_PATTERN = re.compile(
    rf"[{SPACES}]+(?:(?:{'|'.join(EN_NAME_PARTICLES)})[{SPACES}]+)+"
)

# * CONTRACTION
# --------------------------------------------------------------------------
# Matches the ending of words like "We're", "I'm" and "Priya's"
CONTRACTION_PATTERN = re.compile(r"'(?:s|re|ve|ll|d|m)$")

# * POSSESSIVE
# --------------------------------------------------------------------------
# Matches the ending of "Priya's", which is not a part of the name
POSSESSIVE_PATTERN = re.compile(r"['’][sS]$")

# * PREFIX
# --------------------------------------------------------------------------
# Matches the start of a word that can be put before most others, as in
# "Subpackages", "Unscoped" and "Redistributions". Those such as "de" and "co"
# are left out, as many surnames start with them.
PREFIX_PATTERN = re.compile(
    r"^(?:auto|inter|micro|mis|multi|non|post|pre|re|semi|sub|super|un)"
    r"(?=[a-z]{5})"
)

# * SUFFIX
# --------------------------------------------------------------------------
# Matches the end of words that no list has all of, such as "Neuropsychology"
# and "Digitalization". No first name or surname has any of these.
SUFFIX_PATTERN = re.compile(
    r"[a-z]{4}(?:olog(?:y|ies|ists?|ical)|[ai]bility|abilities|ities|nesses"
    r"|i[sz](?:ed|ations?)|izing|at(?:ed|ing|ions?|ors)|isms?|ists|istics?"
    r"|(?:ab|ful|ous)ly|ifie[ds]|[st]ions|ographic|ography|met(?:ry|rics?)"
    r"|scop(?:e|y|ic)|nutrients?|pathic|[ae]ctomy|genesis|ships|wares)$"
)

# * COMPOUND
# --------------------------------------------------------------------------
# Matches between the parts of words like "Content-Type", "Order_Id",
# "System.Out", "OrderId", "HTTPServer" and "CVs". Initials are not split, as
# in "J.Baker".
COMPOUND_PATTERN = re.compile(
    r"[-_]|(?<=\w\w)\.(?=\w\w)"
    r"|(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z](?!$)|s$)"
)

# * DOCUMENT
# --------------------------------------------------------------------------
# Matches the ending of a document, which is often named after a person
DOCUMENT_PATTERN = re.compile(
    r"\.(?:csv|docx?|eml|heic|jpe?g|msg|pdf|png|pptx?|rtf|tiff?|txt|xlsx?"
    r"|zip)$",
    re.IGNORECASE,
)

# * CODE
# --------------------------------------------------------------------------
# Matches a class that can also have a first name, as nothing about a person
# looks like "Rufus::Json" or "new Jasper("
CLASS_PATTERN = re.compile(
    r"\b[A-Z]\w*+(?=::[A-Z])|(?<=\bnew )[A-Z]\w*+(?=\()"
)

# Matches a class, function or constant by the code around it, as in
# "Piwik::getUser", "PojoSerializer(", "L.marker(", "Config.MAX_SHARDS",
# "Ruote.is_tree" and "\Laravel\Horizon\Job". Much alike, but about people, are
# "Okafor(manager)", "McKay(HR)", "Dr.Okafor(Head)", "OkaforCV(1).pdf" and
# "\\Server\Clients\Okafor".
IDENTIFIER_PATTERN = re.compile(
    r"(?=[A-Z\\])(?:"  # Quickly skips all other characters
    r"\b[A-Z]\w*+(?=::)"
    r"|(?<![\w.])(?=[A-Z]\w*(?:\.|[a-z_][A-Z]))"
    r"(?!(?:[MD]rs?|Ms|Prof)\.|Ma?c[A-Z])"
    r"[\w.]++(?=\((?!\f|\w+\)\.\w++(?!\()))"
    r"|(?<![\w.])[A-Z]\w*+\.(?:[A-Z]++_[A-Z_]+|[a-z]++_[a-z_]+)\b(?!\.\w)"
    r"|(?<![^\s'\"(|])(?:\\[A-Z]\w*+){3,}+"
    r")"
)

# Finds a call, such as "getUser(" or "os.path(", or the start of a class. The
# bracket in "report(s)" is not one of a call.
CALL_PATTERN = re.compile(
    r"(?<![\w.-])[a-z_][\w.]*+(?<!\.)\((?!e?s\))|^\s*+class\s\w++[(:]"
)

# Matches a line that imports names, in Python, JavaScript, Java, C# or PHP.
# Its quotes are empty, as in 'import Job from "";'. Sentences such as "use the
# data of Okafor;" and "import data of Okafor from "";" are not one.
IMPORT_PATTERN = re.compile(
    r"\s*+(?:from [\w.]++ import "
    r"|import (?=[\w$]++ from|[^\"{*]*+[{*])[^\"]* from \"\""
    r"|(?:import|namespace|use|using) (?:static )?\w++[.:\\].*;$)"
)

# Finds what a sentence has and a line of code does not, as both can have a
# call: two words in a row, as in "Okafor said getUser(id) fails", a space
# before a bracket, as in "Okafor (getUser(id))", or the start of a table.
SENTENCE_PATTERN = re.compile(
    r"(?<![\w$.@])(?!(?:class|def|function|return)\b)"
    r"(?:[A-Za-z]\w*+[ ][A-Za-z]|[A-Z]\w*+[ ][({])"
    r"|^\s*+\|"
)

# Matches the text in a line of code, which is in quotes and comments
TEXT_IN_CODE_PATTERN = re.compile(
    r"""^\s*\*.*|(?://|\#|/\*).*|"(?:[^"\\]|\\.)*+"?|'(?:[^'\\]|\\.)*+'?"""
    r"|`[^`]*+`?"
)

# * ESCAPE
# --------------------------------------------------------------------------
# Matches escaped characters in JSON text, such as "\n" and "\u00e9".
# Text that was encoded more than once has several backslashes.
ESCAPE_PATTERN = re.compile(r"(?<!\\)(\\+)(?:u([0-9a-fA-F]{4})|[bfnrt])")
