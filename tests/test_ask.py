"""Test ask() with functions that users write themselves.

Description:
    This test module checks which arguments a function receives, that every
    kind of function works, and that users who share a shield never see each
    other's information. Provider SDKs are tested in test_sdk_clients.

Test Classes:
    - TestAskFunctions: Tests functions with different parameters
    - TestAskAsync: Tests asynchronous functions
    - TestIsolation: Tests users who share a shield

Author: LLMShield by brainpolo, 2025-2026
"""

import asyncio
import unittest
from collections import namedtuple
from collections.abc import Awaitable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import wraps
from threading import Barrier
from types import SimpleNamespace

from parameterized import parameterized
from pydantic import RootModel

from llmshield import LLMShield

PROMPT = "I'm Priya Sharma from Dublin"
CLOAKED = "I'm <PERSON_0> from <PLACE_1>"


@dataclass(frozen=True)
class Reply:
    """Reply of a function that a user wrote."""

    text: str


def only_prompt(prompt):
    """Reply to a prompt."""
    return prompt


def create_summary(prompt):
    """Reply to a prompt, with a name like a function of OpenAI."""
    return prompt


def parse_message(message, model="m"):
    """Reply to a message, with a name like a function of OpenAI."""
    return message


def only_messages(messages):
    """Reply to the last message."""
    return messages[-1]["content"]


def anything(**kwargs):
    """Reply to a prompt, given with any other parameters."""
    return kwargs["prompt"]


class TestAskFunctions(unittest.TestCase):
    """Test which arguments a function receives."""

    @parameterized.expand(
        [
            (function.__name__, function)
            for function in (
                only_prompt,
                create_summary,
                parse_message,
                only_messages,
                anything,
            )
        ]
    )
    def test_any_parameters(self, _name, function):
        """Test functions are called with the parameters they have."""
        received = []

        @wraps(function)
        def llm(*args, **kwargs):
            """Record the reply, which repeats the cloaked text."""
            received.append(function(*args, **kwargs))
            return received[-1]

        shield = LLMShield(llm_func=llm)
        self.assertEqual(shield.ask(prompt=PROMPT), PROMPT)
        self.assertEqual(received, [CLOAKED])

    def test_tools_are_passed_on_as_they_are(self):
        """Test functions are only wrapped for an SDK that calls them."""

        def tool():
            """Do nothing."""

        def llm(prompt, tools):
            """Check that the tool is the same object."""
            return str(tools == [tool])

        shield = LLMShield(llm_func=llm)
        self.assertEqual(shield.ask(prompt=PROMPT, tools=[tool]), "True")

    @parameterized.expand([("text", str), ("model", RootModel[str])])
    def test_stream_from_a_function_that_does_not_stream(self, _name, reply):
        """Test the reply arrives as a single chunk."""

        def llm(prompt):
            """Reply with text or a model."""
            return reply(prompt)

        shield = LLMShield(llm_func=llm)
        self.assertEqual(
            list(shield.ask(prompt=PROMPT, stream=True)), [reply(PROMPT)]
        )

    @parameterized.expand(["tools", "response_format", "response_schema"])
    def test_labels_in_definitions_are_not_restored(self, param):
        """Test a column that is only named in the definition of a tool."""

        def sort(prompt, **definitions):
            """Reply with the column to sort by, and the prompt."""
            return {"column": "PERSON_0", "prompt": prompt}

        reply = LLMShield(llm_func=sort).ask(
            prompt=PROMPT, **{param: [{"enum": ["PERSON_0", "PERSON_1"]}]}
        )
        self.assertEqual(reply, {"column": "PERSON_0", "prompt": PROMPT})

    def test_unused_inputs(self):
        """Test a function is not given the inputs that are None."""
        messages = [{"role": "user", "content": PROMPT}]
        for function, inputs in (
            (only_prompt, {"prompt": PROMPT, "message": None}),
            (parse_message, {"prompt": None, "message": PROMPT}),
            (only_messages, {"prompt": None, "messages": messages}),
        ):
            shield = LLMShield(llm_func=function)
            self.assertEqual(shield.ask(**inputs), PROMPT)

    @parameterized.expand([("text", ""), ("none", None), ("list", [])])
    def test_empty_replies(self, _name, reply):
        """Test a reply without content is passed on."""

        def llm(prompt, stream=False):
            """Reply with nothing."""
            return reply

        shield = LLMShield(llm_func=llm)
        self.assertEqual(shield.ask(prompt=PROMPT), reply)
        self.assertEqual(list(shield.ask(prompt=PROMPT, stream=True)), [])

    @parameterized.expand(
        [
            ("dataclass", Reply),
            ("object", lambda text: SimpleNamespace(text=text)),
            ("named_tuple", namedtuple("Pair", "text n", defaults=[5])),
            ("tuple", lambda text: (text, 5)),
            ("set", lambda text: {text, 5}),
            ("list_of_objects", lambda text: [{"a": text}, 5]),
        ]
    )
    def test_replies_of_any_type(self, _name, make_reply):
        """Test a reply that was paid for is never lost."""

        def llm(prompt):
            """Reply with an object."""
            return make_reply(prompt)

        shield = LLMShield(llm_func=llm)
        reply = shield.ask(prompt=PROMPT)
        self.assertEqual(reply, make_reply(PROMPT))
        self.assertIs(type(reply), type(make_reply(PROMPT)))

    @parameterized.expand([(5,), (0.5,), (True,), (b"<PERSON_0>",)])
    def test_replies_without_text(self, reply):
        """Test a number is passed on."""
        shield = LLMShield(llm_func=lambda prompt: reply)
        self.assertIs(shield.ask(prompt=PROMPT), reply)
        self.assertEqual([*shield.ask(prompt=PROMPT, stream=True)], [reply])

    def test_function_that_always_streams(self):
        """Test the text of a generator is restored without stream=True."""

        def llm(prompt):
            """Reply with one character at a time."""
            yield from prompt

        shield = LLMShield(llm_func=llm)
        self.assertEqual("".join(shield.ask(prompt=PROMPT)), PROMPT)

    def test_tool_calls_need_no_content(self):
        """Test tool calls without the content key are accepted."""
        received = []

        def llm(messages):
            """Record the messages, and reply with the tool call."""
            received.extend(messages)
            return messages[-1]["tool_calls"]

        function = {"name": "find", "arguments": '{"name": "Priya Sharma"}'}
        call = {"role": "assistant", "tool_calls": [{"function": function}]}
        reply = LLMShield(llm_func=llm).ask(messages=[call])
        self.assertEqual(reply, call["tool_calls"])
        self.assertNotIn("Priya", str(received))

    @parameterized.expand(["system", "system_prompt", "system_instruction"])
    def test_system_instructions_are_cloaked(self, param):
        """Test system instructions share the placeholders of the prompt."""
        received = {}

        def llm(**kwargs):
            """Record the arguments."""
            received.update(kwargs)
            return "OK"

        LLMShield(llm_func=llm).ask(
            prompt="Email Priya Sharma", **{param: "You assist Priya Sharma"}
        )
        self.assertEqual(received[param], "You assist <PERSON_0>")
        self.assertEqual(received["prompt"], "Email <PERSON_0>")


class TestAskAsync(unittest.IsolatedAsyncioTestCase):
    """Test asynchronous functions."""

    async def test_reply(self):
        """Test awaiting a reply."""

        async def llm(prompt):
            """Reply with the prompt."""
            await asyncio.sleep(0)
            return prompt

        response = LLMShield(llm_func=llm).ask(prompt=PROMPT)
        self.assertIsInstance(response, Awaitable)
        self.assertEqual(await response, PROMPT)

    async def test_reply_in_one_go_when_streaming(self):
        """Test a stream was wanted, but the function does not stream."""

        async def llm(prompt):
            """Reply with the prompt."""
            return prompt

        stream = await LLMShield(llm_func=llm).ask(prompt=PROMPT, stream=True)
        self.assertEqual([chunk async for chunk in stream], [PROMPT])

    async def test_generator(self):
        """Test an asynchronous generator needs no await."""

        async def llm(prompt):
            """Reply one character at a time."""
            for char in prompt:
                yield char

        stream = LLMShield(llm_func=llm).ask(prompt=PROMPT, stream=True)
        self.assertEqual("".join([chunk async for chunk in stream]), PROMPT)


class TestIsolation(unittest.IsolatedAsyncioTestCase):
    """Test users who share a shield."""

    def setUp(self):
        """Set up a shared shield."""
        self.shield = LLMShield()

    def test_threads(self):
        """Test uncloak() without a map uses the map of its own thread."""
        names = ["Priya Sharma", "Tom Okafor", "Aoife Byrne", "Kenji Sato"]
        everyone_has_cloaked = Barrier(len(names))

        def serve(name):
            """Cloak, then uncloak once every other user has cloaked."""
            cloaked, _ = self.shield.cloak(f"Hi {name}")
            everyone_has_cloaked.wait(timeout=10)
            return self.shield.uncloak(cloaked)

        with ThreadPoolExecutor(len(names)) as pool:
            replies = list(pool.map(serve, names))
        self.assertEqual(replies, [f"Hi {name}" for name in names])

    async def test_tasks(self):
        """Test uncloak() without a map uses the map of its own task."""

        async def serve(name):
            """Cloak, then uncloak after the other tasks have cloaked."""
            cloaked, _ = self.shield.cloak(f"Hi {name}")
            await asyncio.sleep(0)
            return self.shield.uncloak(cloaked)

        names = ["Priya Sharma", "Tom Okafor", "Aoife Byrne"]
        self.assertEqual(
            await asyncio.gather(*map(serve, names)),
            [f"Hi {name}" for name in names],
        )

    def test_no_map_in_another_thread(self):
        """Test a thread without a cloak call gets an error, not a leak."""
        self.shield.cloak("Hi Priya Sharma")
        with ThreadPoolExecutor(1) as pool:
            reply = pool.submit(self.shield.uncloak, "Hi <PERSON_0>")
            with self.assertRaises(ValueError):
                reply.result()

    def test_no_map_from_another_shield(self):
        """Test a shield does not use the map of another."""
        self.shield.cloak("Hi Priya Sharma")
        with self.assertRaises(ValueError):
            LLMShield().uncloak("Hi <PERSON_0>")


if __name__ == "__main__":
    unittest.main()
