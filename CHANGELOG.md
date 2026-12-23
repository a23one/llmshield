# Changelog

## [2.2.0] - 2026-12-23

**Fewer Leaks, Async Support, and Safe Sharing**

### Breaking Changes
Check these before you upgrade from 2.1.0:

- **Ordinary Words Are Sent** - Words such as `Baker`, `Mark` and `Page` were hidden nearly everywhere, as they are also the name of a town. Now they are only hidden where they are used as a name. So `Mark finished it` and `Baker is away` leave `Mark` and `Baker` visible, where version 2.1.0 hid them. See "What Is Not Detected" in the README
- **Code and Structured Data** - Words made of ordinary words, such as `TypeError`, `OrderId` and `Content-Type`, are sent as they are, where version 2.1.0 hid them as people. This also leaves a company such as `BrightPath` visible, unless it is on the list of well-known ones or has an ending such as `Ltd`. So are the names of classes and variables, such as `Zorbel` in `class Zorbel(Base):` and `Zorbel_Limit`. A surname that is used like one, as in `send(Okafor)` and `Okafor_CV`, is visible too
- **Placeholders** - A placeholder can have an ending, such as `<PERSON_0_FIRST>`. Code that looks for `<PERSON_\d+>` has to allow for it. The same text can also get other numbers and types than before, so restore a saved response with the entity map that was saved with it, not by cloaking its prompt again
- **System Instructions** - `system`, `system_prompt` and `system_instruction` are cloaked, where they were sent as they are. Use the allowlist for names that the LLM has to see
- **Delimiters** - A delimiter needs a symbol next to the label, so `START` and `END` are refused, as `STARTPERSON_0END` runs into the words around it. So is an end delimiter that ends with the beginning of the start delimiter, such as `|` and `||`, and any with a double quote, backslash or control character, which would break JSON
- **Allowlist** - `allowlist="Priya"` raises a `ValidationError`, as it was read as five letters. Use `allowlist=["Priya"]`
- **Dict Keys** - `uncloak()` also restores the keys of a dict, which it left as they were
- **Pydantic Models** - `uncloak()` returns a Pydantic model within a list or dict as a model of the same type, where it returned a dict
- **Unknown Stream Chunks** - A chunk whose text cannot be found raises a `TypeError`. Before, its Python representation appeared as text
- **Cache** - `max_cache_size` is now the number of messages whose entities are remembered. No conversation is stored. The default is 1,000 instead of 10,000, which could take 2 GB for long documents
- **Beta API Streaming** - OpenAI's `parse` with `stream=True` raises a `UserWarning` instead of printing
- **Custom Providers** - `BaseLLMProvider.execute_raw()` is removed. `call()` can be overridden to change how the LLM is called
- **Removed Functions** - These internal functions could be imported, and are removed: `cloak_prompt.cloak_prompt()`, `detection_utils.extract_*()`, `utils.ask_helper()`, `utils.conversation_hash()`, `utils.normalise_spaces()` and `utils.split_fragments()`. `uncloak_stream_response()` no longer takes delimiters

### New Features
- **Async Support** - `ask()` works with asynchronous clients and functions of every provider, with and without streaming
- **SDK Messages** - The message of an OpenAI or Cohere response, and the `content` of an Anthropic one, can be added to `messages` as it is, without converting it to a dict. Tool calls no longer need a `content` key
- **Names of the Same Person** - `Priya Sharma`, `Priya` and `Ms Sharma` are now `<PERSON_0>`, `<PERSON_0_FIRST>` and `Ms <PERSON_0_LAST>`, so the LLM knows they are one person. The same goes for `Acme Corp` and `Acme`
- **Functions as Tools** - Functions that Google's SDK calls itself receive the real values, and their results and errors are cloaked. Before, they received placeholders, and their results were sent as they are
- **All Message Shapes** - All text in a message is now cloaked, such as content blocks, tool calls, tool results, reasoning and text documents, except for ids, names of functions and files. So are system instructions. Before, only plain text was. The `prediction` of OpenAI and the `documents` of Cohere are cloaked too

### Detection
- **Names** - Names are found with a list of 10,872 first names, and next to capitalised words, titles, initials, contractions and punctuation
- **Surnames on Their Own** - `Singh`, `Khan`, `Yang` and over 150 other surnames were in the list of ordinary words, so stayed visible in `We asked Singh` and `J. Khan`. They are now hidden
- **Names Such as Vincent van Gogh** - Lower-case words within a name no longer split it, which left `Beethoven` visible in `Ludwig van Beethoven`
- **Words With a Hyphen** - `London-based`, `Priya-led` and `ex-Google` are now hidden as `<PLACE_0>-based`, `<PERSON_0>-led` and `ex-<ORGANISATION_0>`. A word such as `Follow-up` directly after a name no longer leaves the name visible, as in `Call Priya Sharma Follow-up`
- **Korean, Chinese and Arabic Names** - Names such as `Kim Jong-un`, `Tsai Ing-wen` and `Bashar al-Assad` are hidden, where all or a part of them was visible
- **Links With Any Scheme** - Links such as `postgres://user:password@host/db`, `ftp://`, `s3://` and `HTTPS://` are hidden as a whole, so passwords in them are too
- **Initials, Greetings and Speech** - `Baker` is hidden in `J. Baker`, `Dear Baker` and `Baker called`, and `Mark` in `Mark and Priya met`
- **Possessives** - `Priya's` is hidden as `<PERSON_0>'s`, and `Priya's Toyota` as a person and a company
- **Known Names** - After `Mark Baker` or `Acme Corp`, `Mark`, `Baker` and `Acme` are hidden too, although they are ordinary words. This also works across separate calls of `cloak()` with the same entity map
- **Tables and Fields** - A place, company or first name that fills a whole cell or field is hidden, even if it is an ordinary word, as in `| Mark | Baker | Reading |` and `"last_name": "Baker"`
- **Ranks** - Any surname is hidden after a rank such as `Sgt.`, `Lt Col` or `Captain`, as it is after `Dr.`
- **Common Sentences** - Names and places are found in sentences such as `Hi Mark`, `Visit London` and `The Paris Office`
- **Names That Are Also Towns or Companies** - `James`, `Mary` and `Tim` are people, so are still hidden after `disable_locations()` and `without_organisations()`
- **Ordinary Words** - Everyday words such as `Home`, `Page` and `Contact` are no longer taken for places or organisations. The list of English words has 112,000 more, such as `Optimizes` and `Remittance`, and words such as `Unscoped` and `Neuropsychology` are recognised by how they start or end
- **Specialist Words** - Military, medical, business and technical words such as `SITREP`, `Troponin`, `Incoterms` and `Kanban` are no longer taken for names. Nor are words made of two others, such as `Timesheet` and `Flightline`, even if they are not on the list
- **Words After a Name** - Only a word that is also a surname is taken for one. So `Emma Baker` is hidden as a whole, but only `Priya` in `Priya Report`, and nothing in `Bill Statement`
- **Names in Code** - Classes, functions and variables stay visible, however unusual their names are, as in `import app.Zorbel;`, `Zorbel::getUser` and `new_client(Zorbel)`. So do classes with a first name in them, as in `JulianDate.now()` and `new Jasper()`. People in quotes, comments and sentences about code are hidden
- **Technical Words** - Words such as `Traceback`, `Kubernetes` and `GraphQL`, file names such as `README.rst`, functions such as `MAX(price)`, and names in code such as `RestTemplateCustomizer` are no longer taken for names
- **Abbreviations** - `NDA Report` and `LLM Integration` are no longer taken for names, nor are abbreviations such as `CVs`
- **Documents** - Names in that of a document or a photo are hidden, as in `Sharma_CV.pdf` and `Emma_Baker_2024.jpg`
- **Languages and Medicines** - Languages, nationalities and common medicines such as `Swahili`, `Kenyan` and `Metformin` are no longer taken for names
- **More Companies** - 97 well-known companies such as `PayPal`, `WhatsApp` and `Snapchat` are added to the list
- **Missing Places** - `Frankfurt`, `Gatwick`, `Hanoi`, `Kobe` and `Osaka` are known places, as are countries and regions such as `South Korea`, `Great Britain`, `Myanmar`, `Kashmir` and `West Bank`, and `Cannot` is no longer taken for a name in messages such as `Cannot open file`
- **States and Regions** - All US states and British counties are known places, as are regions such as `Queensland`, `Kerala` and `Tibet`
- **Companies** - Names with an ending such as `Corp`, `Ltd`, `LLC` or `Inc.` are found, whatever words they are made of
- **JSON** - Names after an escaped line break, and names with escaped letters such as `Jos\u00e9`, are found
- **Phone Numbers** - National numbers such as `020 7946 0958`, `07911 123456`, `06 12 34 56 78` and `98765 43210` are found
- **Timestamps and Decimals** - Numbers such as `1735689600`, `9780306406157` and `2.7182818284` are no longer taken for phone numbers
- **Email Addresses** - Addresses with accents, apostrophes or a final underscore are found, as are those in Markdown such as `_priya@example.com_`
- **More Links** - URLs that start with `www.`, hold a password, or have a host without a dot such as `https://intranet/people` and `http://localhost:8000` are found
- **Instructions** - `Summarise`, `Rephrase`, `Proofread`, `Refactor` and other words that often start a prompt are no longer taken for names, in British or American spelling
- **Footnotes and Tables** - `Priya Sharma²` is hidden as `<PERSON_0>²`, and names in cells separated by a tab are not joined into one
- **Numbers and Links** - Card numbers with spaces or dashes, local numbers such as `+1-555-0123`, and URLs with a port or query are found. Punctuation after a URL is no longer a part of it

### Bug Fixes
- **Overlapping Entities** - An entity within another, such as a name within an email address, no longer corrupts the text
- **Mixed-Up Users** - `uncloak()` and `stream_uncloak()` without an entity map can no longer use the map of another thread or asynchronous task
- **Consistent Placeholders** - Placeholders are numbered in reading order, so are the same on every turn and worker
- **Escaped Placeholders** - Placeholders are also restored if the LLM escapes them for HTML, as in `&lt;PERSON_0&gt;`
- **Placeholders Without Brackets** - Models such as Grok, Llama, Command R and Mistral often write `PERSON_0` or `[PERSON_0]` instead of `<PERSON_0>`, which left it in the response. It is now restored too, unless it is a part of a longer name such as `MY_PERSON_0`
- **Several Streamed Answers** - `ask(stream=True, n=2)` gives the first answer instead of mixing both together
- **Streaming** - Anthropic events and OpenAI usage chunks no longer appear as text, delimiters of several characters can be split between chunks, and text such as `a < b` is not held back
- **Tool Calls** - Quotes and line breaks in restored values no longer break the JSON of tool call arguments
- **Structured Output** - The models in `parsed`, `parsed_output` and the like are restored, not just their text
- **Everything Else in a Response** - Refusals, reasoning, citations and audio transcripts are restored, and cloaked again when they are sent back
- **Pydantic Models** - `uncloak()` works with field aliases, and with values that are longer than a field allows
- **Any Reply** - `ask()` returns a reply of any type, such as a dataclass or a number, where it raised an error after the LLM had been paid for. With `stream=True`, a Pydantic model is given in one go instead of being lost
- **Unused Inputs** - `ask(messages=messages, prompt=None)` no longer passes the empty input on, which the SDKs refuse
- **Streams of Other Libraries** - Chunks of LangChain and Ollama are read as text
- **Allowlisted Names** - An allowlisted `Priya Sharma` stays visible as a whole, where it became `<PERSON_0> Sharma` if the text also had `Priya` on its own
- **Empty Replies** - `ask()` returns an empty reply instead of raising an error
- **Stopping Early** - Closing a stream also closes the connection to the provider
- **Anthropic** - Messages with the `tool` role are converted, and system messages are combined with `system` instead of dropped
- **Google** - `config` is combined with system messages, tools and other parameters instead of replacing them
- **xAI** - `max_tokens` is passed on instead of dropped
- **Your Own Functions** - `my_llm(prompt)` and `create_reply(messages)` work without a `stream` parameter, and functions such as `create_summary(prompt)` are no longer taken for an OpenAI client
- **Version** - `llmshield.__version__` matches the published version
- **Text Like a Placeholder** - If you write `<PERSON_0>` yourself, or `&lt;PERSON_0&gt;`, or have a column such as `PHONE_1` in a text or tool, it is never replaced with personal data, in any message of a conversation
- **Sharing an Entity Map** - Threads that add to one entity map at the same time can no longer give two people the same placeholder, or make `uncloak()` in another thread fail
- **Tool Call Arguments** - Only the text within them is changed. Before, `1.10` became `1.1`, long decimals lost digits, and one of two equal keys was lost
- **Broken Tool Calls** - Arguments that are not valid JSON are passed on to Anthropic and Google as `{"INVALID_JSON": "..."}`, where they were replaced with `{}`
- **Keys and Sets** - Placeholders in the keys of a dict, in sets and in named tuples are restored. Names in the keys of a tool input are cloaked
- **Backslashes in JSON** - The backslash before a name such as `Ünal` is kept in `"C:\\Users\\\u00dcnal"`
- **Escaped Links** - Links such as `https:\/\/example.com\/a`, as in JSON from PHP, are restored as they were, without extra backslashes
- **Long Numbers** - A known phone number is not replaced within a longer number, and numbers on separate lines are not taken for a phone number
- **Links in Markdown** - A link ends at a backtick, or at a bracket that was not opened within it. So `[![Logo](https://a.com/x.png)](https://b.com)` has two links, where it was taken for one

### Performance
- **Faster Import** - Provider SDKs are no longer loaded by `import llmshield`. With all of them installed, it takes 0.03 seconds and 24 MB instead of 0.5 seconds and 110 MB
- **Long Texts** - The time to cloak grows in proportion to the length of the text, however many names are in it. A document of 1 MB takes about 0.3 seconds, and even text made to be slow a few seconds at most
- **Many Entities** - Restoring thousands of different entities in one response takes a few milliseconds
- **Many Numbers** - Numbers in structured output are passed on without further checks. A dict with 100,000 of them takes about 10 milliseconds instead of 160
- **Thread-Safe Cache** - One shield can serve many threads at once

## [2.1.0] - 2026-03-04

**New Providers, Provider Transparency, and Bug Fixes**

This release adds native support for Google Gemini and Cohere, exposes the detected provider for transparency, and fixes several correctness issues.

### New Features
- **Allowlist** - Instance-level and per-call allowlist for excluding specific terms from PII detection with case-insensitive matching
- **Google Gemini Provider** - Native support for the Google GenAI API including function calls
- **Cohere Provider** - Native support for the Cohere Chat API with closure-based client detection
- **xAI Responses API Provider** - Native support for the xAI SDK, replacing OpenAI-compatible workaround with dedicated provider handling
- **Provider Property** - `shield.provider` readonly property exposes the detected LLM provider for transparency and testability

### Bug Fixes
- **Conversation Hash Ordering** - Fixed `conversation_hash` using `frozenset` which ignored message order, causing potential cache collisions for reordered conversations
- **Unicode-Escaped Placeholders** - Fixed uncloaking failure when providers (e.g. Cohere) return unicode-escaped delimiters (`\u003c` instead of `<`) in tool call arguments

### Improvements
- **Provider Detection Ordering** - Module-based detectors now run before duck-typing detectors, preventing false-positive provider matching from Pydantic `extra='allow'` attributes
- **Shared Tool Call Uncloaking** - Extracted common `function.arguments` uncloaking pattern into shared helper, reducing duplication across providers
- **Provider Caching** - Provider is now detected once at initialisation instead of on every `ask()` call

## [2.0.0] - 2026-02-04

**Improved API, Reduced False Positives**

This release makes major improvements to reducing false positives across all entity classes and introduces a more flexible chaining API.

View this release on [PyPI](https://pypi.org/project/llmshield/2.0.0/).

### Improvements
- **Reduced False Positives** - Overhaul of detection logic to prevent cloaking common words
- **Opt-In Concept Detection** - `CONCEPT` detection now disabled by default for technical acronyms
- **Chaining API** - New `without_*` methods for specific PII configuration
- **Scalable Caching** - Default `max_cache_size` increased to 10,000 message turns
- **State-Preserving Chaining** - Methods preserve configurations instead of resetting them

## [1.0.0] - 2025-07-03

**Initial Production Release**

We're excited to announce the first stable release of LLMShield, a production-ready, zero-dependency Python library for protecting sensitive information in LLM interactions.

View this release on [PyPI](https://pypi.org/project/llmshield/1.0.0/).

### Key Features

#### Core Functionality
- **Zero Dependencies** - Pure Python implementation requiring no external packages
- **Universal LLM Compatibility** - Works with OpenAI, Anthropic, xAI, and any OpenAI-compatible provider
- **Automatic PII Detection** - Multi-layered detection system for 9 entity types
- **Streaming Support** - Real-time processing for streaming LLM responses
- **Conversation Memory** - Maintains entity consistency across multi-turn conversations
- **Selective Protection** - Fine-grained control over which entity types to protect

#### Entity Detection Types
- **PERSON** - Names and titles (John Doe, Dr. Smith)
- **ORGANISATION** - Companies and institutions (Microsoft, NHS)
- **EMAIL** - Email addresses with validation
- **PHONE** - International phone number formats
- **CREDIT_CARD** - Credit card numbers with Luhn validation
- **PLACE** - Locations and addresses
- **URL** - Web addresses
- **IP_ADDRESS** - IPv4 addresses
- **CONCEPT** - Uppercase technical terms (API, SQL)

#### Provider Support
Full support includes text chat completions, image inputs (for supported models), structured outputs, and tool calling.

- **OpenAI** - Full support
- **Anthropic** - Full support
- **xAI Grok** - Full support
- **OpenAI-Compatible** - Full support
- Google - Unsupported
- Cohere - Unsupported

#### Advanced Features
- **LRU Cache System** - Configurable caching for optimal performance
- **Custom Delimiters** - Flexible placeholder formatting
- **Tool Call Protection** - Automatic PII protection in function/tool calls
- **High Performance** - O(1) entity lookups, 99.9% faster initialization
- **Thread-Safe** - Singleton pattern with proper locking
- **Comprehensive Testing** - 98.42% code coverage with 707 tests