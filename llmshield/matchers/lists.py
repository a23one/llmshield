"""List of list-based matchers used to detect entities.

Description:
    This module contains lists of keywords and components used for entity
    detection. These lists include person titles, organisation identifiers,
    place components, and punctuation markers that help identify and classify
    different types of entities in text.

Lists:
    EN_PUNCTUATION: Common English punctuation marks
    EN_TITLES: Titles that are always followed by a name
    EN_PERSON_INITIALS: Titles and honorifics for person detection
    EN_FIRST_PERSON: First-person words, which are never names
    EN_MONTHS: Months that are also first names
    EN_NAME_PARTICLES: Lower-case words within a name
    EN_NAME_OPENERS: Words that introduce a name at the start of a sentence
    EN_NAME_SYLLABLES: Syllables of names such as "Ji-woo"
    EN_NAME_PREFIXES: Beginnings of surnames such as "McKay"
    EN_CODE_NAMES: First names that are abbreviations in code
    EN_SPEECH_VERBS: Verbs that follow a person or a company
    EN_NAME_VERBS: Verbs that show that the word before them is a name
    EN_AMBIGUOUS_NAMES: Ordinary words that are also places or organisations
    EN_ORG_ABBREVIATIONS: Endings of company names that can follow a comma
    EN_ORG_COMPONENTS: Endings of company names
    EN_FUNCTION_WORDS: Words that can come before the name of a company
    EN_PLACE_COMPONENTS: Street and place name components

Author:
    LLMShield by brainpolo, 2025-2026
"""

# * Punctuation
# ----------------------------------------------------------------------------
EN_PUNCTUATION = ["!", ",", ".", "?", "\\'", "\\'"]


# * PERSON
# ----------------------------------------------------------------------------
# Titles that are always followed by a name, even one that is also an ordinary
# word ("Dr. White"). Listed without the full stop, as it is often left out.
EN_TITLES = [
    "Mr",
    "Mrs",
    "Ms",
    "Mx",
    "Dr",
    "Prof",
    "Professor",
    # Ranks. "Major" and "General" are left out, as they are mostly ordinary
    # words ("Major Issues").
    "Pte",
    "Cpl",
    "Corporal",
    "Sgt",
    "Sergeant",
    "Lt",
    "Lieutenant",
    "Capt",
    "Captain",
    "Maj",
    "Cdr",
    "Commander",
    "Col",
    "Colonel",
    "Brigadier",
    "Admiral",
]

EN_PERSON_INITIALS = [
    *EN_TITLES,
    "Sir",
    "Lady",
    "Lord",
    "Duke",
    "Duchess",
    "Prince",
    "Princess",
    "King",
    "Queen",
    "CEO",
    "VP",
    "CFO",
    "COO",
    "CTO",
]


# Words that refer to the speaker, so are capitalised without being names
EN_FIRST_PERSON = ["I", "I'm", "I've", "I'll", "I'd"]

# Months that are also first names, so are only names with a surname
EN_MONTHS = ["jan", "april", "may", "june", "august"]

# Lower-case words within a name, as in "Vincent van Gogh", "Juan de la Cruz"
# and "Rio de Janeiro"
EN_NAME_PARTICLES = """
al bin da das de del della den der di dos du el ibn la le van von zu
""".split()  # noqa: SIM905

# Words that introduce a name, so "Hi Mark" and "Ask Will" contain a person
EN_NAME_OPENERS = [
    "Hi",
    "Hello",
    "Hey",
    "Dear",
    "Thanks",
    "Thank",
    "Cheers",
    "Morning",
    "Afternoon",
    "Evening",
    "Welcome",
    "Sorry",
    "Ask",
    "Tell",
    "Contact",
    "Email",
    "Call",
    "Message",
    "Ping",
    "Remind",
    "Invite",
    "Meet",
    "Cc",
    "From",
    "To",
]

# Syllables of Korean and Chinese first names that are listed as English words.
# So "Ji-woo" and "Ing-wen" are names, but "Drop-down" is not.
EN_NAME_SYLLABLES = frozenset(
    """
    ae ah bin chan cheng chi ching chung dong el feng ga gi gun ha hai hee ho
    hong hua hung il im in ing ja ji jin jong ju jun jung ka ki kin kit lam
    lan ling man mi min ming moo moon na nam ping po ra ram ri sang se seo
    shui so soo soon su sun sung te un wai wan wen wing won woo yan yang ye yi
    yin young
    """.split()  # noqa: SIM905
)

# Beginnings of surnames that are listed as English words, so that "McKay" and
# "LaRose" are names, but "OrderId" is not
EN_NAME_PREFIXES = frozenset([*EN_NAME_PARTICLES, "fitz", "mac", "mc", "st"])

# First names that are mostly an abbreviation in code, as in "MaxLength". Any
# other within a word makes it a name, as in "MarkBrown".
EN_CODE_NAMES = frozenset(["len", "max", "val"])

# Verbs that follow a person or a company, but hardly an ordinary word. So
# "Baker" is a name in "Baker called", but not in "Baker is a job".
EN_SPEECH_VERBS = """
agreed asked called complained confirmed emailed explained knows likes
mentioned replied resigned said says thinks told wants wrote
""".split()  # noqa: SIM905

# Verbs that a first name can be followed by, but not a verb or an adjective.
# So "Mark" is a person in "Mark is away" and "Mark isn't here", but not in
# "Mark this as done".
EN_NAME_VERBS = [
    *EN_SPEECH_VERBS,
    *"""
    came can could did does gave got had has is joined left made may must needs
    sent should took was went will won works would
    """.split(),  # noqa: SIM905
]


# * ORGANISATION
# ----------------------------------------------------------------------------
# Endings that can follow a comma, as in "Acme, Inc."
EN_ORG_ABBREVIATIONS = [
    "Corp",
    "CORP",
    "GmbH",
    "Inc",
    "INC",
    "LLC",
    "LLP",
    "L.P",
    "LP",
    "Ltd",
    "LTD",
    "PLC",
    "Plc",
]

# Endings that make any name a company. "Group" and "Company" are left out, as
# they mostly follow ordinary words ("Working Group").
EN_ORG_COMPONENTS = [
    *EN_ORG_ABBREVIATIONS,
    "AG",
    "B.V",
    "BV",
    "Co",
    "Corporation",
    "Holdings",
    "Incorporated",
    "Industries",
    "KG",
    "Limited",
    "Pty",
    "Pvt",
]

# Words before the name of a company that are not a part of it
EN_FUNCTION_WORDS = frozenset(
    """
    a about after an and are as at be because before but by can copyright
    could did do does for from had has have he her his how i if in into is
    it its may might must my of on or our please she should since so that
    the their these they this those to until visit was we were what when
    where which while who why will with would you your
    """.split()  # noqa: SIM905
)

# * PLACES
# ----------------------------------------------------------------------------

EN_PLACE_COMPONENTS = ["St", "St.", "Street", "Road", "Avenue", "Ave", "Rd"]

# * AMBIGUOUS NAMES
# ----------------------------------------------------------------------------
# Ordinary words that are also the name of a well-known place, organisation or
# family. They are only names mid-sentence: "fly to Nice" but not "Nice work".
EN_AMBIGUOUS_NAMES = frozenset(
    [
        "accord",
        "baker",
        "banks",
        "barber",
        "bath",
        "bell",
        "bend",
        "boots",
        "burns",
        "bury",
        "bush",
        "butler",
        "camel",
        "carpenter",
        "chase",
        "coach",
        "converse",
        "cook",
        "cork",
        "corona",
        "delta",
        "discover",
        "dodge",
        "dove",
        "dyer",
        "eureka",
        "fidelity",
        "flint",
        "fox",
        "gap",
        "gates",
        "gray",
        "hardy",
        "ho",
        "lam",
        "lens",
        "liberty",
        "marsh",
        "mills",
        "mobile",
        "moody",
        "nationwide",
        "nice",
        "orange",
        "outlook",
        "peck",
        "progressive",
        "reading",
        "rice",
        "rugby",
        "rye",
        "sandwich",
        "shell",
        "shepherd",
        "sparks",
        "split",
        "stone",
        "subway",
        "target",
        "tide",
        "tours",
        "virgin",
        "visa",
        "walker",
        "ward",
        "weaver",
        "wells",
        "wolf",
    ]
)

# Places and companies better known than the first name spelled the same way
EN_KNOWN_BEFORE_NAMES = frozenset(
    [
        "adelaide",
        "asuncion",
        "austin",
        "aviva",
        "brooklyn",
        "carlisle",
        "chad",
        "chase",
        "cheyenne",
        "dakota",
        "devon",
        "florence",
        "georgia",
        "hamilton",
        "heinz",
        "india",
        "jordan",
        "kent",
        "kia",
        "lourdes",
        "milan",
        "milka",
        "montgomery",
        "orlando",
        "palma",
        "paris",
        "roma",
        "salvador",
        "santiago",
        "savannah",
        "sydney",
        "trinidad",
        "valencia",
        "virginia",
        "zara",
    ]
)
