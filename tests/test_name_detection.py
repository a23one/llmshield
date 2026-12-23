"""Measure how reliably people's names are detected.

Description:
    This test module scores detection on a fixed set of realistic names
    instead of checking single examples, so a change that quietly stops
    detecting names fails the build. The names were chosen independently of
    first_names.txt, and must not be added to it to make a test pass.

Test Classes:
    - TestNameDetection: Scores names found and false alarms raised
    - TestFirstNamesList: Tests the first names dictionary is clean

Author:
    LLMShield by brainpolo, 2025-2026
"""

import unittest

from parameterized import parameterized

from llmshield import LLMShield
from llmshield.cache.entity_cache import get_entity_cache

MIN_DETECTED = 0.95
MIN_UNLISTED_NAMES = 30

FULL_NAMES = """
Emma Wilson, Michael Brown, David Baker, Grace Young, Mark Turner,
Will Cooper, Rose Hill, Jack White, Olivia Bennett, Harry Fletcher,
Charlotte Webb, George Marsh, Amelia Stone, Tyler Brooks, Megan Price,
Heather Long, Dale Carpenter, Faith Banks, Hunter Reed, Dean Fox,
Hannah Clarke, Joshua Reynolds, Lily Parsons, Oscar Wood, Peter Church,
Amber Field, Frank Butler, Holly Day, Bruce Power, Kayla Simmons,
Trevor Banks, Ivy North, Siobhan Gallagher, Niamh Byrne, Cillian Doyle,
Hamish Fraser, Rhys Morgan, Eilidh Campbell, Aoife Brennan, Eoin Kavanagh,
Gethin Pugh, Catriona MacLeod, Priya Sharma, Arjun Patel, Ananya Iyer,
Rohan Gupta, Lakshmi Reddy, Imran Khan, Ayesha Siddiqui, Tharindu Perera,
Deepika Nair, Vikram Singh, Sunita Joshi, Farhan Ahmed, Nusrat Begum,
Dilshan Fernando, Wei Zhang, Mei Lin, Hiroshi Tanaka, Yuki Sato,
Minjun Park, Jisoo Kim, Linh Nguyen, Somchai Wongsakul, Budi Santoso,
Maricel Reyes, Xiaoling Chen, Junjie Liu, Kenji Yamamoto, Haruka Ito,
Seojun Lee, Thuy Tran, Nattapong Srisai, Dewi Lestari, Jomar Santos,
Mohammed Ali, Fatima Hassan, Omar Farouk, Layla Haddad, Yusuf Demir,
Shirin Azadi, Noam Levy, Khalid Mansour, Zeynep Kaya, Parisa Rahimi,
Tariq Aziz, Yael Cohen, Oluwaseun Adeyemi, Chinedu Okafor, Amara Diallo,
Thabo Nkosi, Wanjiku Kamau, Kwame Mensah, Tendai Moyo, Ngozi Eze,
Babajide Ogunleye, Sipho Dlamini, Achieng Otieno, Abena Owusu,
Fatou Ndiaye, Dmitri Volkov, Katarzyna Nowak, Jan Novak, Giulia Rossi,
Matteo Ricci, Hans Becker, Lena Fischer, Pierre Dubois, Camille Laurent,
Lars Andersen, Astrid Lindqvist, Ioannis Papadopoulos, Ana Petrovic,
Joost Bakker, Svetlana Morozova, Zofia Kowalska, Petr Svoboda,
Chiara Bianchi, Jurgen Schmidt, Elodie Moreau, Mikkel Sorensen,
Aino Korhonen, Eleni Georgiou, Marija Horvat, Ines Carvalho, Maria Garcia,
Carlos Ramirez, Xiomara Quispe, Joao Silva, Lucia Fernandez, Diego Torres,
Valentina Rojas, Alejandro Morales, Itzel Mendoza, Thiago Oliveira,
Catalina Vargas, Tane Walker, Leilani Kealoha, Sione Tupou, Hemi Parata,
Mele Fonua
"""
NAMES = [name.strip() for name in FULL_NAMES.split(",")]

# First names with a lower-case part, most of them Korean or Chinese
HYPHENATED_NAMES = """
Ji-woo Min-jun Seo-yeon Jae-in Jong-un Jong-il Geun-hye Myung-bak Dae-jung
Jae-yong Hyun-jin Heung-min Joon-ho Chan-wook Jung-kook Tae-hyung Nam-joon
Ji-sung Yu-na So-yeon Eun-ji Soo-ah Mi-ja Ha-neul Dong-hyun Sang-woo Kyung-soo
Ing-wen Ching-te Kai-shek Tse-tung Ying-jeou Shui-bian Teng-hui Mei-ling
Ka-shing Chee-hwa Yu-ting Chia-ling Wing-yan Jean-luc Jean-pierre Anne-marie
Marie-claire Hans-peter Karl-heinz Abdul-rahman
""".split()  # noqa: SIM905

# Capitalised words with a lower-case part that are not a name
COMPOUNDS = """
Follow-up Non-disclosure Pre-approved E-commerce E-mail Multi-tenancy Drop-down
Co-founder Re-engagement State-of-the-art X-ray T-shirt Mid-term Full-time
Cross-platform Kick-off Log-in Set-up Sign-up Real-time High-quality Top-down
End-to-end Built-in Read-only Post-war Mark-up Long-term Part-time Add-on
Self-employed Well-being Decision-making Third-party One-to-one Non-profit
Check-in Opt-out Step-by-step Up-to-date Vice-president By-product In-depth
""".split()  # noqa: SIM905

# Names in code and structured data that are made of ordinary words
CODE_WORDS = """
TypeError HTTPServer PaymentService OrderId Order_Id Content-Type X-Request-ID
UserIDs CVs TVs MaxResults React.FC System.out NaN Errno StandardScaler Flask
JSONDecodeError TypedDict CharField Kubernetes GraphQL Kafka Optimizes Unscoped
Subpackages Redistributions RestTemplateCustomizer README.rst App.tsx
Report.docx Promise.then OgrCatalogItem.js Neuropsychology Digitalization
Levenshtein Throwable Fieldset Bayesian Haematology LOD MGA X-Ray
Zorbel_Boring ZorbelQuendorSSH Zorbel.load CgroupLimit ZorbelContract
MAX LEN V8 IMG_20240512_WA0012.jpg IMG_4821.HEIC Invoice_May_2024.pdf Zorbel2
VMware MediatR IaaS Timesheet Whitepaper Flightline SITREP Opord Trident Convoy
Newtonsoft.Json Majeure
""".split()  # noqa: SIM905

# People's names that are also made of several parts
ONE_WORD_NAMES = """
McDonald MacLeod DeShawn LaRose DiCaprio VanDyke FitzGerald O'Brien J.Baker
PriyaSharma MarkBrown EmmaBaker Ji-Woo Min-Jun Jean-Luc Baker-Stone Smith-Jones
Okafor.Then Okafor.docx McDonaldFamilyTrust Mark.sharma J.smith Brown.james
OkaforReport.pdf Sharma_CV.docx Okafor-CV Dr.Okafor OkaforSharma Emma_Okafor
EmmaContract KennethKeating Walsh-Keating Passport_Okafor.jpg Müller.We OBrien
Priya_Sharma_2024.pdf Oluwafemi_Balogun_2024-05-12.pdf Goodfellow Blackpool
""".split()  # noqa: SIM905

ORDINARY_TEXT = """
Will you send me the report by Friday?
May I ask a quick question about my order?
Mark this ticket as done when you finish.
Grant access to the finance folder for new starters.
Please update the Quarterly Sales Report before Monday.
The Terms and Conditions apply to every account.
Click Save Changes and then Close Window.
Open Account Settings, choose Privacy, and turn off tracking.
Bill payment is due on the first of each month.
Can you summarise this email in three short bullet points?
Hope this helps. Let me know if anything is unclear.
Our Customer Support Team will reply within two days.
Rose petals and faith in good weather are all you need.
Summer Sale starts next week. Everything Must Go!
How do I reverse a list in place without copying it?
The Head of Marketing approved the Annual Budget.
Add a Frequently Asked Questions page to the site.
What is the difference between a loan and a grant?
Next Steps: review the draft, then share it with the team.
Art and music classes run every Tuesday and Thursday.
Page Not Found. Return Home or Contact Support.
The Project Manager asked for a Status Update.
Don't Miss Out! You'll love it, and we're sure it can't fail.
I’m happy to help. We’ve got this, so don’t worry.
Won't start? It's fine. That's what the U.S. Government said.
Pick Plan B. Contact Support. Take Vitamin C. Take it daily.
Is it safe to restart? Home and Plus users are not affected.
Nice work! Reading the logs helped. Split it into two parts.
Focus on the tests. Ensure they pass. Target the slow ones first.
Shell scripts live in the tools folder. Page 3 lists them all.
- Mobile: call before noon. Street and Road are both required.
Fill in your Street Address below. Road Safety comes first.
Sign the NDA Agreement, then read the LLM Report and the GDPR Policy.
Translate it into Swahili, Punjabi and Kazakh for the Kenyan Embassy.
Take Metformin and Lisinopril after your Echocardiogram.
It happened after World War II, in Phase II of the project.
The invoice is due in May, or by Friday 5 Jan at the latest.
Attach the Bill Statement and the Grant Award to the plan.
"""

# Sentences about code, and people beside a value. "{}" is a function or value
SENTENCES_ABOUT_CODE = """
Okafor said that {} fails
please ask Okafor to run {}
Okafor: {} is broken
- Okafor: fix {}
Hi Okafor, {} returns null
{} was written by Okafor
Why does {} fail for Okafor?
{}: ask Okafor
{} - owner Okafor
{} // TODO Okafor
return the {} result to Okafor;
| Okafor | {} |
| {} | Okafor |
Okafor and {}
Okafor's {} is slow
Okafor ({}) called
Okafor ({}
Okafor {{{}}}
"""
FUNCTIONS = "getUser(id) parse_file() os.path.join(a) App.run() new Foo(bar)"
VALUES = "x@acme.com https://a.com/x 555-123-4567 10.0.0.12 4111111111111111"


class TestNameDetection(unittest.TestCase):
    """Score name detection over a fixed set of names."""

    def assert_detected(self, names, template):
        """Assert that enough of the names are fully cloaked."""
        shield = LLMShield()
        leaked = []
        for name in names:
            prompt = template.format(name)
            cloaked, entity_map = shield.cloak(prompt)
            if any(part in cloaked for part in name.split()):
                leaked.append(name)
            else:
                self.assertEqual(shield.uncloak(cloaked, entity_map), prompt)

        detected = 1 - len(leaked) / len(names)
        self.assertGreaterEqual(
            detected, MIN_DETECTED, f"{detected:.0%} found, leaked: {leaked}"
        )

    @parameterized.expand(
        [
            ("mid_sentence", "please contact {} today"),
            ("after_capitalised_word", "Contact {} today"),
            ("own_line", "Regards,\n{}\nSales Team"),
            ("before_comma", "Hi {}, welcome"),
            ("before_question_mark", "is that {}?"),
            ("quoted", 'the user "{}" is new'),
            ("bracketed", "the owner ({}) is new"),
            ("possessive", "this is {}'s file"),
            ("json", '{{"name":"{}","id":1}}'),
        ]
    )
    def test_full_names_are_cloaked(self, _name, template):
        """Test full names are cloaked wherever they appear."""
        self.assert_detected(NAMES, template)

    @parameterized.expand(["Dr. {}", "Mr {}", "Mrs. {}", "Professor {}"])
    def test_surnames_after_a_title_are_cloaked(self, title):
        """Test a title is enough to cloak any surname."""
        surnames = [name.split()[-1] for name in NAMES]
        self.assert_detected(surnames, f"please ask {title} about it")

    @parameterized.expand(["Singh", "Chan", "Schwartz", "Wu", "Stevens"])
    def test_surnames_on_their_own_are_cloaked(self, name):
        """Test surnames that are not ordinary words."""
        for template in ("We asked {}", "J. {} left", '"last_name": "{}"'):
            cloaked, _ = LLMShield().cloak(template.format(name))
            self.assertNotIn(name, cloaked)

    @parameterized.expand(["Friday", "Thai", "Parkinson's", "Sarbanes-Oxley"])
    def test_words_that_are_also_surnames(self, word):
        """Test words that are far more common than the surname."""
        text = f"It is about {word} matters"
        self.assertEqual(LLMShield().cloak(text), (text, {}))

    def test_names_with_a_middle_initial_are_cloaked(self):
        """Test a middle initial does not split a name in two."""
        names = [name.replace(" ", " J. ", 1) for name in NAMES]
        self.assert_detected(names, "please ask {} about it")

    def test_names_missing_from_the_list_are_cloaked(self):
        """Test detection does not depend on a name being listed."""
        cache = get_entity_cache()
        unlisted = [
            name
            for name in NAMES
            if not cache.is_first_name(name.split()[0].lower())
        ]
        self.assertGreaterEqual(len(unlisted), MIN_UNLISTED_NAMES)
        self.assert_detected(unlisted, "Contact {} today")

    @parameterized.expand(
        [
            ("Nested New York report", "Nested <PLACE_0> report"),
            ("New York Weather is bad", "<PLACE_0> Weather is bad"),
            ("see Sgt Stone New York", "see Sgt <PERSON_0> <PLACE_1>"),
            ("Hi Acme Corp", "Hi <ORGANISATION_0>"),
            ("ask Mr King now", "ask Mr <PERSON_0> now"),
            ("The cafe\u0301 Mark likes", "The cafe\u0301 <PERSON_0> likes"),
            ("April Baker left in April", "<PERSON_0> left in April"),
            ("Will Baker left. Will you?", "<PERSON_0> left. Will you?"),
            ("a London-based firm", "a <PLACE_0>-based firm"),
            ("the New York-based team", "the <PLACE_0>-based team"),
            ("Hong Kong-based", "<PLACE_0>-based"),
            ("Emma Wilson-led team", "<PERSON_0>-led team"),
            ("ex-Google, non-London", "ex-<ORGANISATION_0>, non-<PLACE_1>"),
            ("Omar al-Assad left", "<PERSON_0> al-<PERSON_1> left"),
            ("by J. Baker", "by J. <PLACE_0>"),
            ("Mark and Priya met", "<PERSON_0> and <PERSON_1> met"),
            ("Mark and save", "Mark and save"),
            (
                "Baker called. Target said",
                "<PLACE_0> called. <ORGANISATION_1> said",
            ),
            ("Dear Baker, a Nice Day", "Dear <PLACE_0>, a Nice Day"),
            ("the Priya Report", "the <PERSON_0> Report"),
            ("the Okafor Contract", "the <PERSON_0> Contract"),
            ("ask Priya Baker-Stone", "ask <PERSON_0>"),
            ("For Wall Street", "For <PLACE_0>"),
            ("A Reading List", "A Reading List"),
            (
                "Bo Baker left. Bo did.",
                "<PERSON_0> left. <PERSON_0_FIRST> did.",
            ),
        ]
    )
    def test_where_a_name_starts_and_ends(self, text, expected):
        """Test names beside other capitalised words, and shorter names."""
        self.assertEqual(LLMShield().cloak(text)[0], expected)

    @parameterized.expand(
        [
            "Nice work.",
            "Home-page: x",
            "Cross-platform tools",
            "King Size beds",
            "matches [A-Za-z0-9_]+ and [^A-Fa-f]",
        ]
    )
    def test_capitalised_words_that_are_not_names(self, text):
        """Test words that open a sentence, or have two parts."""
        self.assertEqual(LLMShield().cloak(text), (text, {}))

    @parameterized.expand(
        [
            ("ZHOU Enlai met him", "<PERSON_0> met him"),
            ("ask Dr CHEN today", "ask Dr <PERSON_0> today"),
            ("ask JOHN Baker", "ask <PERSON_0>"),
            ("the KPMG Report", "the <ORGANISATION_0> Report"),
        ]
    )
    def test_names_like_abbreviations(self, text, expected):
        """Test short names in capitals, unlike "LLM Report"."""
        self.assertEqual(LLMShield().cloak(text)[0], expected)

    def test_hyphenated_names(self):
        """Test first names with a lower-case part, beside a surname."""
        self.assert_detected(HYPHENATED_NAMES, "we met {} today")
        for full_name in ("{} Lee", "Kim {}"):
            names = [full_name.format(name) for name in HYPHENATED_NAMES]
            self.assert_detected(names, "we met {} today")

    def test_short_names(self):
        """Test names of which every word is also a syllable."""
        names = ["Li Na", "Xu Jun", "Yang Min", "Lim Hong", "Hui Min"]
        self.assert_detected([*names, "Amy Winehouse"], "we met {} today")
        self.assertEqual(
            LLMShield().cloak("PRIYA SHARMA IN THE OFFICE")[0],
            "<PERSON_0> IN THE OFFICE",
        )

    def test_surname_with_an_ending(self):
        """Test an ordinary surname with the end of a file or no space."""
        cloaked, entity_map = LLMShield().cloak("Emma Brown.pdf by Mark Hall.")
        self.assertEqual(cloaked, "<PERSON_0> by <PERSON_1>.")
        self.assertEqual(entity_map["<PERSON_0>"], "Emma Brown.pdf")

    @parameterized.expand([(word,) for word in COMPOUNDS])
    def test_hyphenated_words(self, word):
        """Test a word such as "Follow-up", and that it hides no name."""
        shield = LLMShield()
        for text in (f"{word} is due", f"the {word} List", f"Startup {word}"):
            self.assertEqual(shield.cloak(text), (text, {}))
        self.assertEqual(
            shield.cloak(f"Send Priya Sharma {word} List")[0],
            f"Send <PERSON_0> {word} List",
        )

    @parameterized.expand([(word,) for word in CODE_WORDS])
    def test_code_words(self, word):
        """Test a word such as "OrderId", and that it hides no name."""
        shield = LLMShield()
        for text in (f"the {word} here", f'{{"{word}": "{word}"}}'):
            self.assertEqual(shield.cloak(text), (text, {}))
        self.assertEqual(
            shield.cloak(f"{word}: Priya Sharma")[0], f"{word}: <PERSON_0>"
        )

    @parameterized.expand([(name,) for name in ONE_WORD_NAMES])
    def test_names_in_one_word(self, name):
        """Test names that are written as words in code are."""
        for template in ("we met {} today", '"Name": "{}"'):
            cloaked, _ = LLMShield().cloak(template.format(name))
            self.assertRegex(cloaked, template.format("<[A-Z]+_0>"))

    @parameterized.expand(
        [
            (
                "python",
                "class OrderView(BaseView):\n    @property\n"
                "    def total(self) -> Decimal:\n"
                "        raise NotImplementedError('Failed')",
            ),
            (
                "typescript",
                "export const List: React.FC<Props> = ({ items }) => {\n"
                "  const [isOpen, setIsOpen] = useState<boolean>(false);\n"
                "  return <Suspense fallback={<Spinner />}/>;\n};",
            ),
            (
                "java",
                "public class OrderService implements Serializable {\n"
                "  private final Map<String, List<Order>> cache =\n"
                "      new ConcurrentHashMap<>();\n}",
            ),
            ("go", "func (s *Server) Start() error { return s.Handler }"),
            (
                "sql",
                "SELECT c.OrderId, MAX(o.Total), LEN(c.Name) FROM Orders o "
                "WHERE o.Status = 'Pending' GROUP BY c.Region",
            ),
            (
                "html",
                '<div class="card"><h1>Welcome</h1> <b>Sign in</b></div>',
            ),
            ("css", ".card { font-family: 'Segoe UI', Roboto; color: #333 }"),
            (
                "yaml",
                "kind: StatefulSet\nspec: { imagePullPolicy: IfNotPresent }",
            ),
            ("bash", 'for f in *.log; do gzip "$f" && echo "Done"; done'),
            (
                "json",
                '{"orderStatus": "Shipped", "PaymentMethod": "CreditCard"}',
            ),
            (
                "http",
                "HTTP/1.1 200 OK\nContent-Type: text/html; charset=utf-8\n"
                "Authorization: Bearer abc\nCache-Control: no-store",
            ),
            (
                "traceback",
                "Traceback (most recent call last):\n"
                '  File "/app/main.py", line 42, in <module>\n'
                "FileNotFoundError: [Errno 2] No such file or directory",
            ),
        ]
    )
    def test_code_is_not_cloaked(self, _language, code):
        """Test code that holds nothing to hide."""
        self.assertEqual(LLMShield().cloak(code), (code, {}))

    def test_names_in_code(self):
        """Test that names in code are hidden, and the code is not."""
        self.assertEqual(
            LLMShield().cloak(
                "# TODO(Priya): ask Max\n"
                "class OrderService(BaseService):\n"
                '    OWNER = "Tom Okafor <tom@example.com>"\n'
                "    HOST = 'https://intranet/OrderId'\n"
                "    sql = \"SELECT MAX(Total) WHERE City = 'Dublin'\"\n"
            )[0],
            "# TODO(<PERSON_0>): ask <PERSON_1>\n"
            "class OrderService(BaseService):\n"
            '    OWNER = "<PERSON_2> <<EMAIL_3>>"\n'
            "    HOST = '<URL_4>'\n"
            "    sql = \"SELECT MAX(Total) WHERE City = '<PLACE_5>'\"\n",
        )

    @parameterized.expand(
        [
            ("class", "class Zorbel(Quendor):\n    # Zorbel is a Quendor"),
            ("variable", "Zorbel zorbel = quendor;\n// a Zorbel of Quendor"),
            ("parameter", "func (z *Zorbel) Run(q Quendor) {\n// Zorbel"),
            ("call", "zorbel = make_client(Quendor)\n# a Quendor client"),
            ("static", "Zorbel::getUser and Quendor::find"),
            ("constructor", "ZorbelSerializer(x), Quendor.marker(x)"),
            ("constant", "Zorbel.TOP_SHARDS and Quendor.is_tree"),
            ("namespace", r"new \Zorbel\Quendor\Job // a Zorbel"),
            (
                "first_name",
                "JulianDate.now(), GrantError.new(x) // JulianDate",
            ),
            (
                "first_name_alone",
                "new Jasper(x), Rufus::Json // Jasper, Rufus",
            ),
            ("import_php", "use Zorbel\\Quendor\\Job;\n// a Zorbel"),
            ("import_java", "import com.x.Zorbel;\nimport x.Quendor;"),
            ("import_python", "from zorbel.x import Zorbel, Quendor"),
            ("import_script", "import { Zorbel, Quendor } from 'zorbel'"),
        ]
    )
    def test_names_that_code_defines(self, _name, code):
        """Test unknown names of classes and variables, also in comments."""
        self.assertEqual(LLMShield().cloak(code), (code, {}))

    @parameterized.expand(
        [
            ("quotes", "save(Zorbel, \"Okafor\", 'Nakamura')"),
            ("comments", "zorbel = run(x)  # Okafor\n// ask Nakamura (QA)"),
            ("another_line", "Zorbel z = run(x);\nOkafor and Nakamura"),
            ("first_name", "class Priya(Zorbel): ..."),
            ("role", "Attendees: Okafor(lead), Priya.Nakamura(manager)"),
            (
                "role_and_name",
                "PriyaNakamura(HR), Thanks.Priya(HR), PriyaCV(1)",
            ),
            ("note", "PriyaNakamura::note is here"),
            ("title", "Dr.Okafor(Head) and Mr. Nakamura(Deputy)"),
            ("file", "OkaforCV.pdf (1), OkaforNakamura(1).docx"),
            ("folder", r"C:\Users\Nakamura\Report, HR\Clients\Okafor\KYC"),
            ("shared_folder", r"\\FS01\Clients\Okafor\KYC, CORP\Nakamura"),
            ("prefix", "McNakamura(HR) and Okafor"),
            ("plural", "report(s) by Okafor or Nakamura"),
            ("setting", "User ID=Okafor;Password=x; Owner=Nakamura"),
            ("list", "Okafor;Nakamura;"),
            ("clauses", "use the data of Okafor;\nimport it from Nakamura;"),
            ("instruction", "import data of Okafor and Nakamura from 'Q3'"),
        ]
    )
    def test_people_beside_code(self, _name, text):
        """Test people are not taken for the classes and variables of code."""
        cloaked, _ = LLMShield().cloak(text)
        for name in ("Okafor", "Nakamura", "Priya"):
            self.assertNotIn(name, cloaked)

    @parameterized.expand(
        [(line,) for line in SENTENCES_ABOUT_CODE.strip().splitlines()]
    )
    def test_people_in_sentences_about_code(self, sentence):
        """Test a sentence with a function or value is not a line of code."""
        for word in (FUNCTIONS + ";" + VALUES).replace(";", " ").split():
            text = sentence.format(word)
            with self.subTest(text):
                self.assertNotIn("Okafor", LLMShield().cloak(text)[0])

    def test_several_names_on_separate_lines(self):
        """Test a contact list is cloaked in full."""
        cloaked, _ = LLMShield().cloak("\n".join(NAMES[:10]))
        for name in NAMES[:10]:
            self.assertNotIn(name, cloaked)

    @parameterized.expand(
        [(line,) for line in ORDINARY_TEXT.strip().splitlines()]
    )
    def test_ordinary_text_is_not_cloaked(self, text):
        """Test ordinary capitalised words are not taken for names."""
        self.assertEqual(LLMShield().cloak(text), (text, {}))


class TestFirstNamesList(unittest.TestCase):
    """Test the contents of the first names dictionary."""

    def test_ordinary_words_are_left_out(self):
        """Test words that are rarely names were removed from the list."""
        ordinary = {"are", "my", "just", "line", "even", "per", "edit", "beta"}
        self.assertFalse(ordinary & get_entity_cache().first_names)

    def test_names_that_are_also_words_are_kept(self):
        """Test common names survive even when they are also words."""
        names = {"mark", "will", "grace", "rose", "jack", "emma"}
        self.assertLessEqual(names, get_entity_cache().first_names)


if __name__ == "__main__":
    unittest.main()
