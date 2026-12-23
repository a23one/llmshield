"""Test the shield with the real client of every supported SDK.

Description:
    Every client is connected to a fake server in memory, so no network or
    API key is needed. The server replies with the placeholders it received.
    This checks that requests are valid for the SDK, that no personal
    information is in them, and that the SDK's own responses are restored.

Test Classes:
    - TestClients: Tests synchronous clients
    - TestResponses: Tests everything that a response can hold
    - TestAsyncClients: Tests asynchronous clients

Author: LLMShield by brainpolo, 2025-2026
"""

import json
import re
import unittest
from collections.abc import AsyncIterator, Iterator
from unittest.mock import patch

import anthropic
import cohere
import httpx
import openai
import xai_sdk
from google import genai
from parameterized import parameterized
from pydantic import BaseModel
from xai_sdk.chat import chat_pb2

from llmshield import EntityConfig, LLMShield
from tests.helpers import get_response_text

PROVIDERS = ["openai", "anthropic", "google", "cohere", "xai"]
SECRETS = ["Priya", "Sharma", "priya@example.com", "Dublin", "Tom", "Okafor"]
PROMPT = "I'm Priya Sharma (priya@example.com) and I live in Dublin."
REPLY = "Noted: Priya Sharma, priya@example.com, Dublin!"
CONVERSATION = [
    {"role": "system", "content": "You assist Priya Sharma."},
    {"role": "user", "content": [{"type": "text", "text": "Who is Tom?"}]},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": "find_person",
                    "arguments": json.dumps({"name": name}),
                },
            }
            for call_id, name in (("a", "Tom Okafor"), ("b", "Priya Sharma"))
        ],
    },
    {"role": "tool", "tool_call_id": "a", "content": "Tom Okafor, Dublin"},
    {"role": "tool", "tool_call_id": "b", "content": "priya@example.com"},
    {"role": "user", "content": "Thanks! Now email Tom Okafor."},
]
# A tool call without personal information
ORDER = {
    "order_id": "48211937",
    "orderStatus": "Shipped",
    "isPriority": True,
    "PaymentMethod": "CreditCard",
    "total": 129.5,
    "items": [{"sku": "A-7781", "quantity": 2}],
    "shipped_at": "2024-05-11T14:32:09Z",
}
ORDER_CALL = [
    {"role": "system", "content": "Use the tools and answer in JSON."},
    {"role": "user", "content": "What is the status of order 48211937?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_Abc123",
                "type": "function",
                "function": {
                    "name": "GetOrderStatus",
                    "arguments": json.dumps(ORDER),
                },
            }
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "call_Abc123",
        "content": json.dumps(ORDER),
    },
]


def as_events(events: list[dict]) -> bytes:
    """Encode events as an API streams them."""
    names = [
        f"event: {event['type']}\n" if "type" in event else ""
        for event in events
    ]
    return "".join(
        f"{name}data: {json.dumps(event)}\n\n"
        for name, event in zip(names, events, strict=True)
    ).encode()


def openai_response(text: str, pieces: list[str]) -> tuple[dict, list[dict]]:
    """Reply as OpenAI does, ending a stream with a usage chunk."""
    base = {"id": "1", "created": 0, "model": "m"}
    message = {"role": "assistant", "content": text}
    choice = {"index": 0, "finish_reason": "stop", "message": message}
    chunks = [[{"index": 0, "delta": {"content": p}}] for p in pieces]
    return (
        {**base, "object": "chat.completion", "choices": [choice]},
        [
            {**base, "object": "chat.completion.chunk", "choices": choices}
            for choices in [*chunks, []]
        ],
    )


def anthropic_response(
    text: str, pieces: list[str]
) -> tuple[dict, list[dict]]:
    """Reply as Anthropic does."""
    message = {
        "id": "1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    return (
        {**message, "content": [{"type": "text", "text": text}]},
        [
            {"type": "message_start", "message": message},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            *(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": piece},
                }
                for piece in pieces
            ),
            {"type": "content_block_stop", "index": 0},
            {"type": "message_stop"},
        ],
    )


def google_response(text: str, pieces: list[str]) -> tuple[dict, list[dict]]:
    """Reply as Google does."""

    def respond(part: str) -> dict:
        """Create a response with a single part."""
        content = {"role": "model", "parts": [{"text": part}]}
        return {"candidates": [{"content": content}]}

    return respond(text), [respond(piece) for piece in pieces]


def cohere_response(text: str, pieces: list[str]) -> tuple[dict, list[dict]]:
    """Reply as Cohere does."""
    message = {
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
    }
    return (
        {"id": "1", "finish_reason": "COMPLETE", "message": message},
        [
            {"type": "message-start", "id": "1"},
            *(
                {
                    "type": "content-delta",
                    "index": 0,
                    "delta": {"message": {"content": {"text": piece}}},
                }
                for piece in pieces
            ),
            {"type": "message-end"},
        ],
    )


HTTP_RESPONSES = {
    "openai": openai_response,
    "anthropic": anthropic_response,
    "google": google_response,
    "cohere": cohere_response,
}


class FakeConnection(httpx.SyncByteStream, httpx.AsyncByteStream):
    """Sends events one by one, and records if it is closed.

    Like a real connection of httpx, it also closes if reading is given up.
    """

    def __init__(self, server: "FakeServer", events: list[dict]) -> None:
        """Prepare to send events."""
        self.server = server
        self.events = events

    def __iter__(self) -> Iterator[bytes]:
        """Send the events."""
        try:
            for event in self.events:
                yield as_events([event])
        finally:
            self.close()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        """Send the events."""
        try:
            for event in self.events:
                yield as_events([event])
        finally:
            self.close()

    def close(self) -> None:
        """Close the connection."""
        self.server.is_closed = True

    async def aclose(self) -> None:
        """Close the connection."""
        self.server.is_closed = True


class FakeServer:
    """Replies to any client with the placeholders of its request."""

    is_closed = False

    def __init__(self, provider: str) -> None:
        """Start without requests."""
        self.provider = provider
        self.requests: list[str] = []

    def reply(self, request: str) -> tuple[str, list[str]]:
        """Write a reply, both complete and in pieces."""
        self.requests.append(request)
        placeholders = dict.fromkeys(re.findall(r"<[A-Z]+_\d+\w*>", request))
        text = f"Noted: {', '.join(placeholders)}!"
        return text, [text[i : i + 4] for i in range(0, len(text), 4)]

    def respond(self, request: httpx.Request) -> httpx.Response:
        """Respond to an HTTP request."""
        body = request.content.decode()
        response, events = HTTP_RESPONSES[self.provider](*self.reply(body))
        if "stream" in request.url.path or json.loads(body).get("stream"):
            return httpx.Response(
                200,
                stream=FakeConnection(self, events),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=response)

    async def respond_async(self, request: httpx.Request) -> httpx.Response:
        """Respond to an asynchronous HTTP request."""
        return self.respond(request)


class FakeXAIStub:
    """Replaces the gRPC connection of the xAI client."""

    def __init__(self, server: FakeServer) -> None:
        """Pass requests on to a server."""
        self.server = server

    def GetCompletion(self, request):  # noqa: N802
        """Reply in one go."""
        text, _ = self.server.reply(str(request))
        output = chat_pb2.CompletionOutput(
            message={"role": "ROLE_ASSISTANT", "content": text}
        )
        return chat_pb2.GetChatCompletionResponse(outputs=[output])

    def GetCompletionChunk(self, request) -> Iterator:  # noqa: N802
        """Reply in pieces."""
        _, pieces = self.server.reply(str(request))
        for piece in pieces:
            output = chat_pb2.CompletionOutputChunk(
                delta={"role": "ROLE_ASSISTANT", "content": piece}
            )
            yield chat_pb2.GetChatCompletionChunk(outputs=[output])


class FakeAsyncXAIStub(FakeXAIStub):
    """Replaces the gRPC connection of the asynchronous xAI client."""

    async def GetCompletion(self, request):  # noqa: N802
        """Reply in one go."""
        return super().GetCompletion(request)

    async def GetCompletionChunk(  # noqa: N802
        self, request
    ) -> AsyncIterator:
        """Reply in pieces."""
        for chunk in super().GetCompletionChunk(request):
            yield chunk


def connect(provider: str, *, is_async: bool = False):
    """Create a shield whose client is connected to a fake server.

    Returns:
        Tuple of (shield, server, arguments that the provider requires)

    """
    server = FakeServer(provider)
    http = (
        httpx.AsyncClient(transport=httpx.MockTransport(server.respond_async))
        if is_async
        else httpx.Client(transport=httpx.MockTransport(server.respond))
    )
    args = {"model": "m"}
    match provider:
        case "openai":
            client = openai.AsyncOpenAI if is_async else openai.OpenAI
            client = client(api_key="test", http_client=http)
            llm_func = client.chat.completions.create
        case "anthropic":
            client = (
                anthropic.AsyncAnthropic if is_async else anthropic.Anthropic
            )
            llm_func = client(api_key="test", http_client=http).messages.create
            args["max_tokens"] = 100
        case "google":
            option = "httpx_async_client" if is_async else "httpx_client"
            client = genai.Client(api_key="test", http_options={option: http})
            models = client.aio.models if is_async else client.models
            llm_func = models.generate_content
        case "cohere":
            client = cohere.AsyncClientV2 if is_async else cohere.ClientV2
            llm_func = client(api_key="test", httpx_client=http).chat
        case "xai":
            client = xai_sdk.AsyncClient if is_async else xai_sdk.Client
            stub = FakeAsyncXAIStub if is_async else FakeXAIStub
            client = client(api_key="test")
            client.chat._stub = stub(server)
            llm_func = client.chat.create
    return LLMShield(llm_func=llm_func), server, args


class TestClients(unittest.TestCase):
    """Test synchronous clients."""

    def assert_nothing_leaked(self, server: FakeServer):
        """Check that a request was made, without personal information."""
        (request,) = server.requests
        for secret in SECRETS:
            self.assertNotIn(secret, request)

    @parameterized.expand(PROVIDERS)
    def test_ask(self, provider):
        """Test a complete response."""
        shield, server, args = connect(provider)
        response = shield.ask(prompt=PROMPT, **args)
        self.assertEqual(get_response_text(response), REPLY)
        self.assert_nothing_leaked(server)

    @parameterized.expand(PROVIDERS)
    def test_stream(self, provider):
        """Test a streaming response."""
        shield, server, args = connect(provider)
        chunks = list(shield.ask(prompt=PROMPT, stream=True, **args))
        self.assertEqual("".join(chunks), REPLY)
        self.assertGreater(len(chunks), 1)
        self.assert_nothing_leaked(server)

    @parameterized.expand(PROVIDERS)
    def test_conversation_with_tools(self, provider):
        """Test system messages, content blocks, tool calls and results."""
        shield, server, args = connect(provider)
        response = shield.ask(messages=CONVERSATION, **args)
        self.assert_nothing_leaked(server)
        for value in ("Priya Sharma", "Tom Okafor", "Dublin", SECRETS[2]):
            self.assertIn(value, get_response_text(response))

    @parameterized.expand(PROVIDERS)
    def test_nothing_to_hide(self, provider):
        """Test the names, ids and values of a tool call stay as they are."""
        requests = []
        for config in (None, EntityConfig(frozenset())):
            shield, server, args = connect(provider)
            shield = LLMShield(llm_func=shield.llm_func, entity_config=config)
            shield.ask(messages=ORDER_CALL, **args)
            requests += server.requests
        self.assertEqual(*requests)

    @parameterized.expand(
        [
            ("openai", "prediction", {"type": "content", "content": PROMPT}),
            ("cohere", "documents", [PROMPT, {"data": {"text": PROMPT}}]),
        ]
    )
    def test_other_parameters_with_text(self, provider, param, value):
        """Test text that is sent beside the messages."""
        shield, server, args = connect(provider)
        messages = [{"role": "user", "content": "Is Tom Okafor known?"}]
        shield.ask(messages=messages, **{param: value}, **args)
        self.assert_nothing_leaked(server)
        self.assertIn("Is <PERSON_0> known?", server.requests[0])
        self.assertIn("I'm <PERSON_1> (<EMAIL_2>)", server.requests[0])


class Person(BaseModel):
    """Structured output."""

    name: str
    city: str


def find_person(name: str) -> str:
    """Find where a person lives."""
    return f"{name} lives in Dublin, near Tom Okafor"


async def find_person_async(name: str) -> str:
    """Find where a person lives."""
    return find_person(name)


def call_find_person(tool) -> list[tuple[dict, list[dict]]]:
    """Reply as Google does to call a function, then to repeat its result."""
    call = {"name": tool.__name__, "args": {"name": "<PERSON_0>"}}
    content = {"role": "model", "parts": [{"functionCall": call}]}
    response = {"candidates": [{"content": content}]}
    pieces = ["<PERSON_0> & <PERS", "ON_3>, <PLACE_2>"]
    return [
        (response, [response]),
        google_response("".join(pieces), pieces),
    ]


FOUND = "Priya Sharma & Tom Okafor, Dublin"

TOOL_CALL = {
    "id": "a",
    "type": "function",
    "function": {"name": "f", "arguments": '{"to": "<PERSON_0>"}'},
}
OPENAI_MESSAGE = {
    "role": "assistant",
    "content": "Hi <PERSON_0>",
    "refusal": "Not for <PERSON_0>",
    "reasoning_content": "This is <PERSON_0>",
    "tool_calls": [TOOL_CALL],
}
ANTHROPIC_CONTENT = [
    {"type": "thinking", "thinking": "This is <PERSON_0>", "signature": "s"},
    {
        "type": "text",
        "text": "Hi <PERSON_0>",
        "citations": [
            {
                "type": "char_location",
                "cited_text": "I'm <PERSON_0>",
                "document_index": 0,
                "document_title": "CV of <PERSON_0>",
                "start_char_index": 0,
                "end_char_index": 9,
            }
        ],
    },
    {"type": "tool_use", "id": "a", "name": "f", "input": {"to": "<PLACE_2>"}},
]
COHERE_MESSAGE = {
    "role": "assistant",
    "tool_plan": "Ask <PERSON_0>",
    "content": [{"type": "text", "text": "Hi <PERSON_0>"}],
    "tool_calls": [TOOL_CALL],
    "citations": [
        {
            "start": 3,
            "end": 13,
            "text": "<PERSON_0>",
            "sources": [
                {"type": "tool", "id": "1", "tool_output": {"x": "<PLACE_2>"}}
            ],
        }
    ],
}


class TestResponses(unittest.TestCase):
    """Test everything that a response can hold."""

    @parameterized.expand(
        [
            (
                "openai",
                "parse",
                {"response_format": Person},
                lambda response: response.choices[0].message.parsed,
            ),
            (
                "anthropic",
                "parse",
                {"output_format": Person},
                lambda response: response.parsed_output,
            ),
            (
                "google",
                "generate_content",
                {
                    "response_mime_type": "application/json",
                    "response_schema": Person,
                },
                lambda response: response.parsed,
            ),
        ]
    )
    def test_structured_output(self, provider, method, options, get_parsed):
        """Test the model that an SDK creates is restored."""
        shield, server, args = connect(provider)
        output = '{"name": "<PERSON_0>", "city": "<PLACE_2>"}'
        server.reply = lambda request: (output, [])
        llm_func = getattr(shield.llm_func.__self__, method)
        response = LLMShield(llm_func=llm_func).ask(
            prompt=PROMPT, **args, **options
        )
        self.assertEqual(
            get_parsed(response), Person(name="Priya Sharma", city="Dublin")
        )

    @parameterized.expand(
        [
            (
                "openai",
                {
                    "id": "1",
                    "created": 0,
                    "model": "m",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": OPENAI_MESSAGE,
                        }
                    ],
                },
                lambda response: response.choices[0].message,
            ),
            (
                "anthropic",
                {
                    **anthropic_response("", [])[0],
                    "content": ANTHROPIC_CONTENT,
                },
                lambda response: response,
            ),
            (
                "cohere",
                {"id": "1", "finish_reason": "X", "message": COHERE_MESSAGE},
                lambda response: response.message,
            ),
        ]
    )
    def test_message_sent_back(self, provider, body, get_message):
        """Test every text is restored, then cloaked when it is sent back."""
        shield, server, args = connect(provider)
        question = {"role": "user", "content": PROMPT}
        with patch.dict(HTTP_RESPONSES, {provider: lambda *_: (body, [])}):
            message = get_message(shield.ask(messages=[question], **args))
            restored = message.model_dump_json()
            # Signed reasoning has to be sent back as it was received
            self.assertEqual(
                restored.count("<PERSON_0>"), provider == "anthropic"
            )
            self.assertNotIn("<PLACE_2>", restored)

            result = {"role": "tool", "tool_call_id": "a", "content": "Done"}
            for sent_back in (message, message.model_dump()):
                shield.ask(messages=[question, sent_back, result], **args)
        placeholders = 1 + json.dumps(body).count("<PERSON_0>")
        for request in server.requests[1:]:
            self.assertEqual(request.count("<PERSON_0>"), placeholders)
            for secret in SECRETS:
                self.assertNotIn(secret, request)

    @parameterized.expand([(False,), (True,)])
    def test_function_called_by_the_sdk(self, stream):
        """Test Google's SDK can call a function with real values."""
        shield, server, args = connect("google")
        replies = iter(call_find_person(find_person))
        with patch.dict(HTTP_RESPONSES, google=lambda *_: next(replies)):
            response = shield.ask(
                prompt=PROMPT, tools=[find_person], stream=stream, **args
            )
            text = "".join(response) if stream else response.text
        self.assertEqual(text, FOUND)
        self.assertIn("<PERSON_0> lives in", server.requests[1])
        for secret in SECRETS:
            self.assertNotIn(secret, "".join(server.requests))

    @parameterized.expand(["openai", "anthropic", "google", "cohere"])
    def test_stopping_early(self, provider):
        """Test the connection is closed, so that the provider stops too."""
        shield, server, args = connect(provider)
        stream = shield.ask(prompt=PROMPT, stream=True, **args)
        next(stream)
        self.assertFalse(server.is_closed)
        stream.close()
        self.assertTrue(server.is_closed)


class TestAsyncClients(unittest.IsolatedAsyncioTestCase):
    """Test asynchronous clients."""

    @parameterized.expand(PROVIDERS)
    async def test_ask(self, provider):
        """Test a complete response."""
        shield, server, args = connect(provider, is_async=True)
        response = await shield.ask(prompt=PROMPT, **args)
        self.assertEqual(get_response_text(response), REPLY)
        self.assertNotIn("Priya", server.requests[0])

    @parameterized.expand(PROVIDERS)
    async def test_stream(self, provider):
        """Test a streaming response."""
        shield, server, args = connect(provider, is_async=True)
        stream = shield.ask(prompt=PROMPT, stream=True, **args)
        if not isinstance(stream, AsyncIterator):
            stream = await stream
        chunks = [chunk async for chunk in stream]
        self.assertEqual("".join(chunks), REPLY)
        self.assertGreater(len(chunks), 1)
        self.assertNotIn("Priya", server.requests[0])

    @parameterized.expand([(find_person,), (find_person_async,)])
    async def test_function_called_by_the_sdk(self, tool):
        """Test Google's SDK can call a function with real values."""
        shield, server, args = connect("google", is_async=True)
        replies = iter(call_find_person(tool))
        with patch.dict(HTTP_RESPONSES, google=lambda *_: next(replies)):
            response = await shield.ask(prompt=PROMPT, tools=[tool], **args)
        self.assertEqual(response.text, FOUND)
        for secret in SECRETS:
            self.assertNotIn(secret, "".join(server.requests))

    # The asynchronous SDK of Google only closes when garbage is collected
    @parameterized.expand(["openai", "anthropic", "cohere"])
    async def test_stopping_early(self, provider):
        """Test the connection is closed, so that the provider stops too."""
        shield, server, args = connect(provider, is_async=True)
        stream = shield.ask(prompt=PROMPT, stream=True, **args)
        if not isinstance(stream, AsyncIterator):
            stream = await stream
        await anext(stream)
        self.assertFalse(server.is_closed)
        await stream.aclose()
        self.assertTrue(server.is_closed)


if __name__ == "__main__":
    unittest.main()
