<div align="center">

# 🛡️ LLMShield

[![Python 3.12 | 3.13 | 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/downloads/)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero-green.svg)](https://pypi.org/project/llmshield/)
[![PyPI version](https://img.shields.io/pypi/v/llmshield.svg)](https://pypi.org/project/llmshield/)

**A lightweight, zero-dependency Python library for protecting PII in LLM interactions.**

_Designed for seamless integration into API-driven applications with minimal configuration._

</div>

## Overview

LLMShield delivers reliable detection and protection of sensitive information in English in LLM interactions by automatically redacting PII before sending context to the underlying LLM provider SDK. LLMShield then restores the redacted PII from the response.

### Key Features

| Core Capabilities | Advanced Features |
|-------------------|-------------------|
| **Zero Dependencies**<br/>Pure Python implementation | **Conversation Memory**<br/>Multi-turn support with entity consistency |
| **Entity Detection**<br/>Automatic identification using multi-layered analysis | **Streaming Support**<br/>Real-time processing for streaming responses |
| **Selective Protection**<br/>Granular control over specific entity types | **Performance Optimised**<br/>Efficient architecture with intelligent caching |
| **Universal Compatibility**<br/>Works with major LLM providers | **Ready for Production**<br/>Reliable and secure for service integration |

## Installation

```bash
pip install llmshield
```

## Quick Start

### Provider Compatibility

LLMShield has been fully tested with these providers:

| Provider | Status | Features |
|----------|--------|----------|
| **OpenAI Chat Completions API** | Full Support | Chat, Structured Output, Streaming, Tools |
| **Anthropic Messages API** | Full Support | Chat, Structured Output, Streaming, Tools |
| **Google Gemini API** | Full Support | Chat, Structured Output, Streaming, Tools |
| **Cohere Chat API** | Full Support | Chat, Structured Output, Streaming, Tools |
| **xAI Responses API** | Full Support | Chat, Structured Output, Streaming, Tools |
| **OpenAI Compatibility Standard** | Full Support | Chat, Structured Output, Streaming, Tools |

> **Note:** Due to model behaviour differences, slight performance variations may occur. Tune parameters and PII filtration levels based on your requirements.

### Basic Usage

```python
from openai import OpenAI
from llmshield import LLMShield

# Initialise with any LLM provider
client = OpenAI(api_key="your-api-key")
shield = LLMShield(llm_func=client.chat.completions.create)

# Single request with automatic protection
messages = [
    {
        "role": "user",
        "content": "Draft an email to Sarah Johnson at sarah.j@techcorp.com",
    }
]
response = shield.ask(model="gpt-4", messages=messages)

# Multi-turn conversation with entity consistency
messages = [
    {"role": "user", "content": "I'm John Smith from Acme Corp"},
    {"role": "assistant", "content": "Hello! How can I help you?"},
    {"role": "user", "content": "Email me at john@acme.com"},
]
response = shield.ask(model="gpt-4", messages=messages)
```

### Streaming Support

```python
messages = [
    {
        "role": "user",
        "content": "Generate a report about Jane Doe (jane@example.com)",
    }
]
response_stream = shield.ask(model="gpt-4", messages=messages, stream=True)

for chunk in response_stream:
    print(chunk, end="", flush=True)
```

### Async Support

With an asynchronous client, await the result:

```python
from openai import AsyncOpenAI

client = AsyncOpenAI(api_key="your-api-key")
shield = LLMShield(llm_func=client.chat.completions.create)

response = await shield.ask(model="gpt-4", messages=messages)

async for chunk in await shield.ask(
    model="gpt-4", messages=messages, stream=True
):
    print(chunk, end="", flush=True)
```

To stop reading early, close the stream with `stream.close()`, or `await stream.aclose()` if it is asynchronous. This also closes the connection, so the provider stops writing. A `for` loop over `shield.ask(...)` does this by itself when you `break`.

> **Note:** The asynchronous Cohere and xAI clients, and your own asynchronous generators, return a stream directly. Use `async for chunk in shield.ask(..., stream=True)` for these, without `await`.

### Structured Output and Tools

Use the `parse` function of the SDK as the LLM function. The model that it creates is restored:

```python
from pydantic import BaseModel


class Customer(BaseModel):
    name: str
    city: str


shield = LLMShield(llm_func=client.chat.completions.parse)
response = shield.ask(
    model="gpt-4o", messages=messages, response_format=Customer
)
customer = response.choices[
    0
].message.parsed  # Customer(name="Sarah Johnson", ...)
```

> **Note:** The SDK creates the model while it still holds placeholders. So use `str` for personal information, as a field such as `EmailStr` refuses `<EMAIL_0>`.

To continue after a tool call, add the message of the response to the conversation, as you would without a shield. All its text is cloaked again:

```python
messages.append(response.choices[0].message)
messages.append(
    {"role": "tool", "tool_call_id": tool_call.id, "content": result}
)
response = shield.ask(model="gpt-4o", messages=messages, tools=tools)
```

Google's SDK can call your functions itself. They receive the real values, while Google only receives placeholders, also in their results and error messages:

```python
def find_customer(name: str) -> dict:
    """Find a customer by name."""
    return database.find(name)  # Called with "Sarah Johnson"


shield = LLMShield(llm_func=client.models.generate_content)
response = shield.ask(
    model="gemini-2.5-flash",
    prompt="Find Sarah Johnson",
    tools=[find_customer],
)
```

### Your Own LLM Function

Any function that takes a `prompt`, a `message` or `messages` works. It only receives `stream` if it has that parameter.

```python
def my_llm(prompt: str) -> str: ...


shield = LLMShield(llm_func=my_llm)
response = shield.ask(prompt="Hi, I'm John (john@example.com)")
```

### Manual Protection (Advanced)

For custom LLM integrations:

```python
shield = LLMShield()

# Protect sensitive information
cloaked_prompt, entity_map = shield.cloak(
    "Contact John Doe at john.doe@company.com or call +1-555-0123"
)
print(cloaked_prompt)
# Output: "Contact <PERSON_0> at <EMAIL_1> or call <PHONE_2>"

# Process with LLM
llm_response = your_llm_function(cloaked_prompt)

# Restore original entities
restored_response = shield.uncloak(llm_response, entity_map)
```

> **Important:** Individual `cloak()` and `uncloak()` methods support single messages only and do not maintain conversation history. For multi-turn conversations with entity consistency across messages, use the `ask()` method.

### What Gets Cloaked

`ask()` cloaks all text that it sends in:

- `prompt` and `message`
- `messages`, including lists of content blocks, tool calls, tool results and text documents
- System instructions, given as a message, as `system`, `system_prompt` or `system_instruction`, or within Google's `config`
- `prediction` of OpenAI, and `documents` of Cohere

> **Important:** Images, PDFs and other files are sent as they are, as they hold no text that can be scanned. Tool definitions and other parameters, such as `metadata` or the `name` of a message, are not cloaked either, so keep PII out of them. The same goes for the results of tools that the provider or its SDK runs through MCP.

> **Note:** While streaming, only the text of the first answer is returned. To receive tool calls, or several answers with `n`, do not use `stream=True`.

> **Note:** Signed reasoning, such as the `thinking` blocks of Anthropic, keeps its placeholders, as it has to be sent back exactly as it was received.

## High-Level Data Flow

<div align="center">

```mermaid
graph LR
    A["Raw Input<br/>'Contact Dr. Smith at smith@hospital.org'"] --> B["Entity Detection<br/>PERSON: Smith<br/>EMAIL: smith@hospital.org"]

    B --> C["PII Anonymisation<br/>'Contact Dr. <PERSON_0> at <EMAIL_1>'"]

    C --> D["LLM Processing<br/>Safe text sent to<br/>OpenAI, Claude, etc."]

    D --> E["Response Restoration<br/>Placeholders → Original PII"]

    E --> F["Protected Output<br/>'I'll help you contact Dr. Smith<br/>at smith@hospital.org'"]

    %% Styling
    classDef flowStyle fill:#f8f9fa,stroke:#495057,stroke-width:2px,color:#212529
    classDef detectionStyle fill:#e8f4f8,stroke:#0c63e4,stroke-width:2px,color:#212529
    classDef anonymisationStyle fill:#fff3cd,stroke:#856404,stroke-width:2px,color:#212529
    classDef llmStyle fill:#f0e6ff,stroke:#6f42c1,stroke-width:2px,color:#212529
    classDef restorationStyle fill:#d1ecf1,stroke:#0c5460,stroke-width:2px,color:#212529

    class A flowStyle
    class B detectionStyle
    class C anonymisationStyle
    class D llmStyle
    class E restorationStyle
    class F flowStyle
```

</div>

## Under the Hood: System Architecture

<div align="center">

```mermaid
graph LR
    subgraph Input ["Input Layer"]
        A["Textual Input<br/>Contains PII Entities"]
    end

    subgraph Detection ["Entity Detection Engine"]
        B["Configurable Waterfall Detection<br/>• Phase 1: Pattern Recognition (RegEx)<br/>• Phase 2: Numerical Validation (Luhn)<br/>• Phase 3: Linguistic Analysis (NLP)<br/>• Selective Type Filtering (EntityConfig)<br/>9 Entity Types: PERSON, ORGANISATION, EMAIL, etc."]
    end

    subgraph Cloaking ["Entity Anonymisation"]
        C["Classification & Tokenization<br/>PII → Typed Placeholders<br/>Deterministic Mapping<br/>Format: <TYPE_INDEX>"]
    end

    subgraph Provider ["LLM Provider Interface"]
        D["Provider-Agnostic API Gateway<br/>Supported: OpenAI, Anthropic Claude,<br/>Google Gemini, Azure OpenAI,<br/>AWS Bedrock, Custom Endpoints"]
    end

    subgraph Restoration ["Entity De-anonymisation"]
        E["Inverse Token Mapping<br/>Placeholder Detection<br/>Bidirectional Text Reconstruction<br/>Integrity Preservation"]
    end

    subgraph Output ["Output Layer"]
        F["Reconstructed Response<br/>Original PII Restored<br/>Stream-Compatible"]
    end

    subgraph Memory ["State Management System"]
        G["Shared Entity Dictionaries<br/>LRU Cache of Detected Entities<br/>Hash-Based Message Recognition<br/>O(1) Lookup Complexity"]
    end

    %% Primary data flow
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F

    %% State management interactions
    Memory -.->|"Recalls Entities of<br/>Earlier Messages"| B

    %% Styling
    classDef inputStyle fill:#f8f9fa,stroke:#495057,stroke-width:2px,color:#212529
    classDef detectionStyle fill:#e8f4f8,stroke:#0c63e4,stroke-width:2px,color:#212529
    classDef cloakingStyle fill:#fff3cd,stroke:#856404,stroke-width:2px,color:#212529
    classDef providerStyle fill:#f0e6ff,stroke:#6f42c1,stroke-width:2px,color:#212529
    classDef restorationStyle fill:#d1ecf1,stroke:#0c5460,stroke-width:2px,color:#212529
    classDef outputStyle fill:#d4edda,stroke:#155724,stroke-width:2px,color:#212529
    classDef memoryStyle fill:#f8d7da,stroke:#721c24,stroke-width:2px,color:#212529

    class A inputStyle
    class B detectionStyle
    class C cloakingStyle
    class D providerStyle
    class E restorationStyle
    class F outputStyle
    class G memoryStyle
```

</div>

## Entity Detection

The library detects and protects the following entity types:

| Entity Type | Examples | Placeholder Format |
|-------------|----------|--------------------|
| **Person** | John Doe, or Smith in Dr. Smith | `<PERSON_0>` |
| **Organisation** | Acme Corp, Toyota | `<ORGANISATION_0>` |
| **Place** | London, Main Street | `<PLACE_0>` |
| **Email** | user@domain.com | `<EMAIL_0>` |
| **Phone** | +1-555-0123, 020 7946 0958 | `<PHONE_0>` |
| **URL** | https://example.com, www.example.com, postgres://user:password@host/db | `<URL_0>` |
| **Credit Card** | 4111-1111-1111-1111 | `<CREDIT_CARD_0>` |
| **IP Address** | 192.168.1.1 | `<IP_ADDRESS_0>` |

### What Is Not Detected

Detection uses lists and patterns, not a language model, so it cannot find everything. These stay visible:

- **Other kinds of data** - Dates of birth, social security, passport and bank account numbers, coordinates, postcodes and IPv6 addresses
- **Surnames that are ordinary words, on their own** - `We asked Brown`, `J. Brown` and `"last_name": "Brown"`. They are hidden next to a first name (`Emma Brown`), after a title or rank (`Mr Brown`, `Sgt. Brown`, but not `Major Brown` or `General Brown`), and wherever they are repeated after `Emma Brown`. A short East Asian name can be made of two such words, as in `Park Min` and `Sun Hong`. A rare surname that is two words in one, such as `Winehouse`, is also only hidden next to a first name. About 2,300 common ones, such as `Goodfellow`, are always hidden
- **Places and companies that are ordinary words, at the start of a sentence, line or list item** - `Reading is a town`. About 70 well-known ones, such as `Reading`, `Baker` and `Shell`, are hidden in the middle of a sentence (`We flew to Nice`), before a verb such as `said` or `called`, after an initial or a greeting (`J. Baker`, `Dear Baker`), and if they fill a whole table cell or field (`"city": "Reading"`)
- **First names that are ordinary words, at the start of a sentence** - `Mark finished it`, as it could also be `Mark finished tasks as done`. They are hidden before about 40 common verbs (`Mark is`, `Mark said`) or another first name (`Mark and Priya`), in the middle of a sentence, and on a line or in a table cell of their own. A few rare ones, such as `Charity`, are not recognised as names
- **Companies made of ordinary words** - `Bright Path` and `BrightPath`, as the latter looks like `PaymentService` or `OrderId` in code. They are hidden if they are well known (`PayPal`) or have an ending such as `Ltd`. Well-known ones can stay visible next to another capitalised word, as in `Contact Google`. Also visible is a surname in one word with an ordinary one, such as `SharmaInvoice` and `Sharma_CV`. It is hidden with a first name (`PriyaInvoice`), and in the name of a document (`Sharma_CV.pdf`). A double surname of ordinary words, such as `Cook-Hall`, is also visible on its own, but not in `Emma Cook-Hall` or `Mr Cook-Hall`
- **Ordinary words after a name, unless they are also a surname** - `Okafor Drive` and `Priya Report` become `<PERSON_0> Drive` and `<PERSON_0> Report`. A name that is an ordinary word itself, such as `Walker` in `Walker Report`, can stay visible
- **Surnames in a line of code, outside quotes and comments** - `send(Okafor)` and `owner = Okafor;`, as they look like a class or variable. They then stay visible in the whole text. First names are hidden, and so are surnames in quotes and comments, and in sentences such as `Okafor said send(x) fails`
- **Names in lower case or with digits** - `ask priya sharma` and `PriyaSharma99`. Digits in the name of a document are fine (`Priya_Sharma_2024.pdf`). Titles and ranks in capitals (`SGT Baker`) are not recognised either
- **Surnames in capitals on their own** - `SMITH called` and `"last_name": "SMITH"`, as they look like an abbreviation. They are hidden after a first name or title (`MARY SMITH`, `Mr SMITH`)
- **Phone numbers without an area or country code** - `555-0123`

> **Note:** Code and structured data are sent as they are, apart from what has to be hidden in them, such as a name in a comment or a link. The name of a tool that is not on the word list, such as `Appwrite`, can still be taken for a person. To keep it visible, use `LLMShield(allowlist=["Appwrite"])`.

### Names of the Same Person

People are rarely called by the same name throughout a text. Names that belong together share a number, so the LLM knows who is who:

```python
shield.cloak(
    "Priya Sharma called. Priya wants a refund, so please email Ms Sharma."
)
# "<PERSON_0> called. <PERSON_0_FIRST> wants a refund, so please email Ms <PERSON_0_LAST>."
```

| Ending | Meaning | Example |
|--------|---------|---------|
| `_FIRST`, `_LAST` | First name or surname | Priya, Sharma |
| `_SHORT` | Shorter name | Acme, for Acme Corp |
| `_FULL` | Full name, if a shorter one came first | Priya Sharma, after Priya |

A name that fits several people, such as `Priya` after both Priya Sharma and Priya Patel, gets a number of its own.

> **Note:** A placeholder is also restored if the LLM escapes it for HTML or JSON, as in `&lt;PERSON_0&gt;`. If it changes the placeholder in any other way, the placeholder stays visible.

> **Note:** Everything that was cloaked is restored exactly as it was, also if your text holds something like `<PERSON_0>` itself. There is one exception: escaped characters within a value, as in `Jos\u00e9` or a link with `\u0026`, come back as `José` and `&`, which means the same in JSON and code. If you call `cloak()` with an entity map, placeholders that are already in that map are left as they are, so a text can be cloaked twice.

## Built-in Memory for Multi-Turn Conversations

> **Note:** LLMShield maintains entity consistency across conversation turns, ensuring the same person or organisation receives the same placeholder throughout the session. This memory is built-in with zero external dependencies.

<div align="center">

```mermaid
sequenceDiagram
    participant User
    participant LLMShield
    participant LLM

    User->>LLMShield: "I'm John Doe from Acme Corp"
    LLMShield->>LLM: "I'm <PERSON_0> from <ORGANISATION_1>"
    LLM->>User: "Hello John Doe! How can I help?"

    User->>LLMShield: "Email john.doe@acme.com"
    LLMShield->>LLM: "Email <EMAIL_2>"
    LLM->>User: "I'll send it to john.doe@acme.com"
```

</div>

## Provider Setup Examples

<details>
<summary><strong>OpenAI Configuration</strong> - Standard & Beta APIs with full feature support</summary>

```python
from openai import OpenAI
import llmshield

# Configuration constants
OPENAI_API_KEY = "your-openai-api-key"
AI_MAX_RETRIES = 3
AI_TIMEOUT = 30.0
OPENAI_MODEL = "gpt-4o"

# Initialise OpenAI client
openai_client = OpenAI(
    api_key=OPENAI_API_KEY,
    max_retries=AI_MAX_RETRIES,
    timeout=AI_TIMEOUT,
)

# Standard Chat Completions API
openai_shield = llmshield.LLMShield(
    llm_func=openai_client.chat.completions.create
)

# Beta API with Structured Output
openai_beta_shield = llmshield.LLMShield(
    llm_func=openai_client.beta.chat.completions.parse
)

# Usage examples
messages = [
    {
        "role": "user",
        "content": "Draft email to john.doe@company.com about Q4 report",
    }
]

response = openai_shield.ask(model=OPENAI_MODEL, messages=messages)

# Streaming with protection
messages = [
    {"role": "user", "content": "Generate customer report for Alice Smith"}
]

for chunk in openai_shield.ask(
    model=OPENAI_MODEL, messages=messages, stream=True
):
    print(chunk, end="", flush=True)
```

</details>

<details>
<summary><strong>xAI Configuration</strong> - OpenAI-compatible with zero additional setup</summary>

```python
from openai import OpenAI  # xAI uses OpenAI SDK
import llmshield

# Configuration constants
XAI_BASE_URL = "https://api.x.ai/v1"
XAI_API_KEY = "your-xai-api-key"
AI_MAX_RETRIES = 3
AI_TIMEOUT = 30.0
XAI_MODEL = "grok-beta"

# Initialise xAI client
xai_client = OpenAI(
    base_url=XAI_BASE_URL,
    api_key=XAI_API_KEY,
    max_retries=AI_MAX_RETRIES,
    timeout=AI_TIMEOUT,
)

# Create shield - identical to OpenAI setup
xai_shield = llmshield.LLMShield(llm_func=xai_client.chat.completions.create)

# Usage with xAI models
messages = [
    {
        "role": "user",
        "content": "Analyse customer data: John Smith, john@company.com, +1-555-0123",
    }
]

response = xai_shield.ask(model=XAI_MODEL, messages=messages)

# Multi-turn conversations with entity consistency
messages = [
    {"role": "user", "content": "I'm Sarah Johnson from TechCorp"},
    {"role": "assistant", "content": "Hello! How can I help you?"},
    {"role": "user", "content": "Email me the report at sarah.j@techcorp.com"},
]

response = xai_shield.ask(model=XAI_MODEL, messages=messages)
```

</details>

<details>
<summary><strong>Anthropic Configuration</strong> - Native Messages API with advanced tool support</summary>

```python
from anthropic import Anthropic
import llmshield

# Configuration constants
ANTHROPIC_API_KEY = "your-anthropic-api-key"
AI_MAX_RETRIES = 3
AI_TIMEOUT = 30.0
ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"

# Initialise Anthropic client
anthropic_client = Anthropic(
    api_key=ANTHROPIC_API_KEY,
    max_retries=AI_MAX_RETRIES,
    timeout=AI_TIMEOUT,
)

# Create shield with Messages API
anthropic_shield = llmshield.LLMShield(
    llm_func=anthropic_client.messages.create
)

# Usage with Claude models
messages = [
    {
        "role": "user",
        "content": "Review customer info: Alice Cooper, alice@musiccorp.com",
    }
]

response = anthropic_shield.ask(model=ANTHROPIC_MODEL, messages=messages)

# Streaming support
messages = [{"role": "user", "content": "Generate report for client data"}]

for chunk in anthropic_shield.ask(
    model=ANTHROPIC_MODEL, messages=messages, stream=True
):
    print(chunk, end="", flush=True)

# Tool usage with PII protection
PHONE_TOOL_SCHEMA = {
    "name": "make_call",
    "description": "Make a phone call",
    "input_schema": {
        "type": "object",
        "properties": {"phone": {"type": "string"}},
        "required": ["phone"],
    },
}

messages = [{"role": "user", "content": "Call John Doe at +1-555-0123"}]

response = anthropic_shield.ask(
    model=ANTHROPIC_MODEL, messages=messages, tools=[PHONE_TOOL_SCHEMA]
)
```

</details>

<details>
<summary><strong>OpenAI-Compatible Providers</strong> - Universal setup for any OpenAI-compatible API</summary>

```python
from openai import OpenAI
import llmshield

# Configuration constants - customize for your provider
PROVIDER_BASE_URL = "https://api.your-provider.com/v1"
PROVIDER_API_KEY = "your-provider-api-key"
AI_MAX_RETRIES = 3
AI_TIMEOUT = 30.0
PROVIDER_MODEL = "provider-specific-model"

# Generic OpenAI-compatible provider setup
compatible_client = OpenAI(
    base_url=PROVIDER_BASE_URL,
    api_key=PROVIDER_API_KEY,
    max_retries=AI_MAX_RETRIES,
    timeout=AI_TIMEOUT,
)

# Create shield - same interface for all providers
provider_shield = llmshield.LLMShield(
    llm_func=compatible_client.chat.completions.create
)

# Usage with any OpenAI-compatible provider
messages = [
    {
        "role": "user",
        "content": "Process data: Emma Wilson, emma@startup.io, 192.168.1.100",
    }
]

response = provider_shield.ask(model=PROVIDER_MODEL, messages=messages)
```

**Compatible Providers Include:**

- **Together AI** • **Fireworks AI** • **Anyscale** • **Replicate**
- **Groq** • **Perplexity** • **DeepInfra** • **OpenRouter**
- **Local deployments** (Ollama, vLLM, etc.)

</details>

> **Zero Learning Curve:** Same `LLMShield` interface works across all providers. Switch between OpenAI, xAI, Anthropic, and compatible providers without changing your code structure.

## Configuration

### Custom Delimiters

```python
shield = LLMShield(start_delimiter="[[", end_delimiter="]]")
# Entities appear as [[PERSON_0]], [[EMAIL_1]], etc.
```

A delimiter needs a symbol next to the label, as in `<<` or `[PII:`, so that a placeholder never runs into the text around it. `START` and `END` are refused, as are double quotes and backslashes, which would break JSON.

### Conversation Caching

A conversation needs no storage. `ask()` cloaks its messages in reading order, so the same conversation gets the same placeholders on every turn, on any worker, and after a restart.

To avoid scanning earlier messages again on every turn, each `LLMShield` instance remembers the entities it found in recent messages, in an **LRU (Least Recently Used) cache**:

```python
shield = LLMShield(
    llm_func=your_llm_function,
    max_cache_size=5_000,  # Messages to remember. Default: 1,000
)
```

- **Size** - Count the messages in the conversations that a worker serves at the same time. A smaller cache only costs time, never consistency: about 0.1 ms to scan a forgotten chat message again.
- **Memory** - A message takes about 0.2 KB, plus 0.15 KB for each entity in it. The default size takes about 1 MB when full with 5 entities per message, and 15 MB with 100.
- **Contents** - The entities themselves are kept in memory, as they are needed to cloak the message again. The rest of the message is not: it is recognised by its hash.
- **Sharing** - An instance can be shared by any number of threads and asynchronous tasks. Use one entity map per conversation or document: `cloak()` has to read the whole map if another thread or instance used it last, so one that keeps growing for all users gets slower.

### Selective PII Detection

> **New in v2.0+:** LLMShield supports chaining for selective entity detection. This allows you to selectively disable specific types of PII protection based on your requirements while maintaining a clean, readable configuration.

#### Factory Methods for Common Configurations

```python
from llmshield import LLMShield

# Opt-In: Enable ALL detection (including CONCEPTS like GDPR/KYC)
shield = LLMShield.enable_all()

# Disable location-based entities (PLACE, IP_ADDRESS, URL)
shield = LLMShield.disable_locations()

# Baseline Chaining (Start with everything, then subtract)
shield = (
    LLMShield.enable_all()
    .without_locations()
    .without_persons()
    .without_concepts()
)

# Disable contact information (EMAIL, PHONE)
shield = LLMShield.disable_contacts()

# Enable only financial entities (CREDIT_CARD)
shield = LLMShield.only_financial()
```

#### Custom Entity Configuration

For fine-grained control, use the `EntityConfig` class:

```python
from llmshield import LLMShield
from llmshield.entity_detector import EntityConfig, EntityType

# Create custom configuration
config = EntityConfig().with_disabled(
    EntityType.EMAIL,  # Disable email detection
    EntityType.PHONE,  # Disable phone detection
    EntityType.URL,  # Disable URL detection
)

shield = LLMShield(entity_config=config)

# Or enable only specific types
config = EntityConfig().with_enabled(
    EntityType.PERSON,  # Only detect persons
    EntityType.CREDIT_CARD,  # Only detect credit cards
)

shield = LLMShield(entity_config=config)
```

#### Available Entity Types

<details>
<summary><strong>All configurable entity types</strong></summary>

```python
EntityType.PERSON  # Names (John Doe, Dr. Smith)
EntityType.ORGANISATION  # Companies (Microsoft Corp)
EntityType.PLACE  # Locations (London, Main Street)
EntityType.EMAIL  # Email addresses
EntityType.PHONE  # Phone numbers
EntityType.URL  # Web addresses
EntityType.CREDIT_CARD  # Credit card numbers
EntityType.IP_ADDRESS  # IP addresses
EntityType.CONCEPT  # Acronyms (GDPR, KYC) - [OPT-IN ONLY]
```

> **Note on CONCEPT Detection**: In v2.0+, `EntityType.CONCEPT` is **disabled by default** to prevent false positives with technical documentation. Use `.enable_all()` or `.with_enabled(EntityType.CONCEPT)` to activate it.

</details>

#### Using Selective Detection with ask()

Selective detection works seamlessly with the `ask()` method for end-to-end protection:

```python
from openai import OpenAI
from llmshield import LLMShield

client = OpenAI(api_key="your-api-key")

# Create shield that ignores URLs and IP addresses
shield = LLMShield.disable_locations(llm_func=client.chat.completions.create)

# This will protect names and emails but allow URLs through
messages = [
    {
        "role": "user",
        "content": "Contact John Doe at john@company.com or visit https://company.com",
    }
]
response = shield.ask(model="gpt-4", messages=messages)
# Cloaked: "Contact <PERSON_0> at <EMAIL_1> or visit https://company.com"
```

#### Recommended Configurations

- **Customer service**: Disable `PLACE` and `URL` if not handling location data
- **Financial applications**: Use `only_financial()` for credit card protection only
- **Internal tools**: Disable `PERSON` detection if processing system logs
- **Public APIs**: Enable all types for maximum protection

## Language Support

LLMShield currently supports English only. See [What Is Not Detected](#what-is-not-detected) for its limits.
We plan to add support for other languages in the future.

## Development

### Setup

Requires [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
git clone https://github.com/a23one/llmshield.git
cd llmshield
uv sync
```

This creates a `.venv/` with Python 3.14 and installs all dev dependencies.

### Testing

```bash
# Run all tests
make tests

# Generate coverage report
make coverage

# Run linting and formatting
make ruff

# Check documentation coverage
make doc-coverage
```

### Building and Publishing

```bash
# Build the package
make build
```

### Publishing to PyPI (maintainers only)

1. **Update version** in `pyproject.toml` and `llmshield/__init__.py` (a test checks that they match)
2. **Run quality checks**:

   ```bash
   make tests
   make coverage
   make ruff
   ```

3. **Build and publish**:

   ```bash
   make build
   uv run twine upload dist/*
   ```

## Security Considerations

| Security Aspect | Recommendation |
|-----------------|----------------|
| **Validation** | Validate cloaked outputs before LLM transmission |
| **Storage** | Securely store entity mappings for persistent sessions |
| **Delimiters** | Choose delimiters that don't conflict with your data format. |
| **Input Validation** | Implement comprehensive input validation |
| **Auditing** | Regularly audit entity detection accuracy |

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines and contribution process.

## License

This project is licensed under the **GNU Affero General Public License v3.0** - see [LICENSE.txt](LICENSE.txt) for details.

The list of English words in `llmshield/matchers/dicts/corpus/scowl.txt` is made from the English Speller Database (SCOWL), Copyright 2000-2026 by Kevin Atkinson. Its licence is at the top of the file.

## Support

For questions, issues, or feature requests:

- **GitHub Issues**: [Report bugs or request features](https://github.com/a23one/llmshield/issues)
- **Documentation**: [Full documentation](https://a23one.github.io/llmshield/)
- **Community**: [Discussions and support](https://github.com/a23one/llmshield/discussions)

## Maintainers

- **Aditya Dedhia** ([@adityadedhia](https://github.com/adityadedhia))
- **Sebastian Andres** ([@S-andres0694](https://github.com/S-andres0694))

## Production Usage

LLMShield is used in production environments by [brainful.one](https://brainful.one) to protect user data confidentiality.