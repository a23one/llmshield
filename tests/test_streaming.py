"""Test streaming response uncloaking and buffer handling.

Description:
    Tests for streaming response handling including chunk processing,
    buffer management, partial placeholders, and edge cases.

Author:
    LLMShield by brainpolo, 2025-2026
"""

import unittest
from types import SimpleNamespace

from parameterized import parameterized

from llmshield.uncloak_stream_response import (
    uncloak_async_stream_response,
    uncloak_stream_response,
)

Chunk = SimpleNamespace
NO_TEXT = Chunk(text=None, message=Chunk(content=Chunk(text=None)))


class MockChatCompletionChunk:
    """Mock OpenAI ChatCompletionChunk for testing."""

    def __init__(self, content: str | None):
        """Initialise mock chunk with content."""
        self.choices = [
            type(
                "MockChoiceDelta",
                (),
                {"delta": type("MockDelta", (), {"content": content})()},
            )()
        ]


class TestStreamUncloaking(unittest.TestCase):
    """Test streaming response uncloaking."""

    def setUp(self):
        """Set up test fixtures."""
        self.entity_map = {"<PERSON_0>": "John"}

    def test_openai_chunk_content_extraction(self):
        """Test OpenAI ChatCompletionChunk content extraction."""

        def chunk_stream():
            """Yield mock OpenAI chunks with mixed content."""
            yield MockChatCompletionChunk("Hello")
            yield MockChatCompletionChunk(None)
            yield MockChatCompletionChunk("<PERSON_0>")

        result = list(uncloak_stream_response(chunk_stream(), self.entity_map))
        self.assertEqual(result, ["Hello", "John"])

    def test_final_buffer_yield(self):
        """Test remaining buffer content is yielded at end of stream."""

        def chunk_stream():
            """Yield a single text chunk for buffer testing."""
            yield "Remaining text"

        result = list(uncloak_stream_response(chunk_stream(), self.entity_map))
        self.assertEqual(result, ["Remaining text"])

    def test_partial_placeholder_completes(self):
        """Test partial placeholder that completes across chunks."""

        def chunk_stream():
            """Yield chunks with a split placeholder."""
            yield "<PERSON"
            yield "_0>"
            yield " additional content at end"

        result = list(uncloak_stream_response(chunk_stream(), self.entity_map))
        self.assertEqual(result, ["John", " additional content at end"])

    def test_incomplete_placeholder_then_text(self):
        """Test incomplete placeholder followed by non-placeholder text."""

        def mock_stream():
            """Yield an incomplete placeholder followed by text."""
            yield "<PERSON"
            yield "_incomplete and then regular text"

        result = list(uncloak_stream_response(mock_stream(), self.entity_map))
        self.assertEqual(result, ["<PERSON_incomplete and then regular text"])

    def test_stream_ends_within_placeholder(self):
        """Test text that was held back is not lost."""
        result = uncloak_stream_response(iter(["Hi <PERS"]), self.entity_map)
        self.assertEqual("".join(result), "Hi <PERS")

    def test_placeholder_at_end_of_stream(self):
        """Test placeholder that completes at the very end."""

        def mock_stream():
            """Yield chunks completing a placeholder at end."""
            yield "Hello <PERSON_"
            yield "0>"

        result = list(uncloak_stream_response(mock_stream(), self.entity_map))
        self.assertEqual(result, ["Hello ", "John"])

    @parameterized.expand(
        [
            (
                "openai_chunk_with_none",
                [MockChatCompletionChunk(None)],
                [],
            ),
            (
                "openai_chunk_with_content",
                [MockChatCompletionChunk("Hello")],
                ["Hello"],
            ),
            (
                "mixed_chunk_types",
                [MockChatCompletionChunk("Hi "), "<PERSON_0>"],
                ["Hi ", "John"],
            ),
            (
                "openai_none_then_text",
                [MockChatCompletionChunk(None), "regular text"],
                ["regular text"],
            ),
        ]
    )
    def test_chunk_processing(self, _name, chunks, expected):
        """Test various chunk processing scenarios."""

        def chunk_stream():
            """Yield all chunks from the parameterised input."""
            yield from chunks

        result = list(uncloak_stream_response(chunk_stream(), self.entity_map))
        self.assertEqual(result, expected)

    def test_number_without_end_delimiter(self):
        """Test the number of a placeholder that can go on in the next text."""
        entity_map = {"ID_1": "Ann", "ID_12": "Tom"}
        chunks = ["To ID_1", "2, ID_1", ".", " ID_", "1"]
        self.assertEqual(
            list(uncloak_stream_response(chunks, entity_map)),
            ["To ", "Tom, ", "Ann.", " ", "Ann"],
        )

    def test_empty_chunks_in_stream(self):
        """Test stream with empty chunks interspersed."""

        def mock_stream():
            """Yield text chunks interspersed with empties."""
            yield ""
            yield "Hello"
            yield ""
            yield " World"
            yield ""

        result = list(uncloak_stream_response(mock_stream(), entity_map={}))
        self.assertEqual(result, ["Hello", " World"])

    @parameterized.expand(["<PERSON_0>", "[[PERSON_0]]", "##PERSON_0##"])
    def test_placeholder_split_anywhere(self, placeholder):
        """Test a placeholder is restored wherever the chunks end."""
        text = f"Hi {placeholder}! 1 < 2 [a] #b"
        entity_map = {placeholder: "Priya"}
        for size in range(1, len(text)):
            chunks = [text[i : i + size] for i in range(0, len(text), size)]
            with self.subTest(size):
                self.assertEqual(
                    "".join(uncloak_stream_response(chunks, entity_map)),
                    "Hi Priya! 1 < 2 [a] #b",
                )

    def test_placeholder_without_delimiters_split_anywhere(self):
        """Test it is only restored if it is a word of its own."""
        text = "PERSON_1, MY_PERSON_1 PERSON_12 PERSON_1_ID [PERSON_1]"
        entity_map = {"<PERSON_1>": "Priya"}
        for size in range(1, len(text)):
            chunks = [text[i : i + size] for i in range(0, len(text), size)]
            with self.subTest(size):
                self.assertEqual(
                    "".join(uncloak_stream_response(chunks, entity_map)),
                    "Priya, MY_PERSON_1 PERSON_12 PERSON_1_ID [Priya]",
                )

    def test_only_the_first_answer_is_given(self):
        """Test several answers in one stream are not mixed up."""
        chunks = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        index=index, delta=SimpleNamespace(content=text)
                    )
                ]
            )
            for index, text in ((1, "No "), (0, "Hi "), (1, "way"), (0, "Ann"))
        ]
        self.assertEqual(
            "".join(uncloak_stream_response(chunks, {})), "Hi Ann"
        )

    @parameterized.expand(
        [
            ("openai", Chunk(choices=[Chunk(delta=Chunk(content=None))])),
            ("anthropic", Chunk(type="content_block_delta", delta=NO_TEXT)),
            ("cohere", Chunk(type="content-delta", delta=NO_TEXT)),
            ("google", Chunk(candidates=[], text=None)),
            ("xai", ("", Chunk(content=None))),
            ("unknown_event", Chunk(type="ping")),
            ("nothing", None),
        ]
    )
    def test_chunks_without_text(self, _name, chunk):
        """Test chunks that hold no text, in between those that do."""
        chunks = ["Hi <PER", chunk, "SON_0>"]
        self.assertEqual(
            "".join(uncloak_stream_response(chunks, self.entity_map)),
            "Hi John",
        )

    @parameterized.expand(
        [
            ("langchain", lambda t: Chunk(content=t, type="AIMessageChunk")),
            ("ollama", lambda t: Chunk(model="m", message=Chunk(content=t))),
        ]
    )
    def test_chunks_of_other_libraries(self, _name, make_chunk):
        """Test chunks that have text where most libraries put it."""
        chunks = [make_chunk(text) for text in ("Hi <PER", "", "SON_0>")]
        self.assertEqual(
            "".join(uncloak_stream_response(chunks, self.entity_map)),
            "Hi John",
        )

    @parameterized.expand(
        [("object", Chunk(text="Hi")), ("dict", {"text": "Hi"}), ("int", 5)]
    )
    def test_chunks_that_are_not_known(self, _name, chunk):
        """Test they are refused, instead of shown as Python code."""
        with self.assertRaisesRegex(TypeError, type(chunk).__name__):
            list(uncloak_stream_response(["Hi", chunk], self.entity_map))

    def test_map_that_grows(self):
        """Test a name that a function of the SDK adds during the stream."""
        entity_map = {}

        def generate():
            """Add a name while streaming."""
            yield "Hi "
            entity_map["<PERSON_0>"] = "Aoife"
            yield "<PERSON"
            yield "_0>"

        stream = uncloak_stream_response(generate(), entity_map)
        self.assertEqual("".join(stream), "Hi Aoife")

    def test_text_is_not_held_back(self):
        """Test only text that may begin a placeholder waits."""
        chunks = ["if a < b", " and <b>", " <PER", "FECT>"]
        self.assertEqual(
            list(uncloak_stream_response(chunks, self.entity_map)),
            ["if a < b", " and <b>", " ", "<PERFECT>"],
        )

    def test_buffer_with_whitespace_only(self):
        """Test buffer with only whitespace content."""

        def mock_stream():
            """Yield whitespace-only chunks then content."""
            yield "   "
            yield "\t\n"
            yield "actual content"

        result = list(uncloak_stream_response(mock_stream(), entity_map={}))
        self.assertEqual(result, ["   ", "\t\n", "actual content"])


class FakeStream:
    """Stream of an SDK, which has a connection to close."""

    is_closed = False

    def __iter__(self):
        """Yield text without end."""
        while True:
            yield "Hi "

    def close(self):
        """Close the connection."""
        self.is_closed = True


class FakeAsyncStream(FakeStream):
    """Asynchronous stream of an SDK."""

    async def __aiter__(self):
        """Yield text without end."""
        while True:
            yield "Hi "

    async def close(self):
        """Close the connection."""
        self.is_closed = True


class TestClosing(unittest.IsolatedAsyncioTestCase):
    """Test stopping early also stops the provider."""

    def test_stream(self):
        """Test the connection is closed with the generator."""
        stream = FakeStream()
        for _ in uncloak_stream_response(stream, {}):
            break
        self.assertTrue(stream.is_closed)

    async def test_async_stream(self):
        """Test the connection is closed with the generator."""
        stream = FakeAsyncStream()
        chunks = uncloak_async_stream_response(stream, {})
        await anext(chunks)
        await chunks.aclose()
        self.assertTrue(stream.is_closed)

    async def test_nothing_to_close(self):
        """Test iterables that have no connection."""
        self.assertEqual([*uncloak_stream_response(["Hi"], {})], ["Hi"])

        class Chunks:
            """Asynchronous iterable without a close method."""

            async def __aiter__(self):
                """Yield text once."""
                yield "Hi"

        chunks = uncloak_async_stream_response(Chunks(), {})
        self.assertEqual([chunk async for chunk in chunks], ["Hi"])

    async def test_async_generator(self):
        """Test the cleanup of a generator runs."""
        cleaned_up = []

        async def generate():
            """Yield text without end."""
            try:
                while True:
                    yield "Hi "
            finally:
                cleaned_up.append(True)

        chunks = uncloak_async_stream_response(generate(), {})
        await anext(chunks)
        await chunks.aclose()
        self.assertEqual(cleaned_up, [True])


if __name__ == "__main__":
    unittest.main()
