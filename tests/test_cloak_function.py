"""Test functions that an SDK calls on behalf of the LLM.

Description:
    Google's SDK calls the functions given to it as tools, and sends their
    results straight back to the LLM. These tests check that a function gets
    real values, while the LLM only sees placeholders. The SDK itself is
    tested in test_sdk_clients.

Test Classes:
    - TestCloakFunction: Tests synchronous and asynchronous functions

Author: LLMShield by brainpolo, 2025-2026
"""

import inspect
import unittest
from dataclasses import dataclass

from parameterized import parameterized
from pydantic import BaseModel

from llmshield import LLMShield
from llmshield.cloak_function import cloak_function

NAME = "Priya Sharma"


class Customer(BaseModel):
    """Result of a function."""

    name: str


@dataclass
class Order:
    """Another result of a function."""

    customer: str


def cloak(function):
    """Wrap a function, for an LLM that has seen a name."""
    shield = LLMShield()
    entity_map = {"<PERSON_0>": NAME}
    return cloak_function(
        function, lambda text: shield.cloak(text, entity_map)[0], entity_map
    )


class TestCloakFunction(unittest.IsolatedAsyncioTestCase):
    """Test functions with placeholders for arguments."""

    def test_arguments_are_restored(self):
        """Test the function gets real values, however they are given."""

        def greet(name: str, *, others: list) -> bool:
            """Greet people."""
            return name == NAME and others == [{"name": NAME}]

        self.assertTrue(
            cloak(greet)("<PERSON_0>", others=[{"name": "<PERSON_0>"}])
        )

    @parameterized.expand(
        [
            ("text", f"{NAME} is here", "<PERSON_0> is here"),
            ("dict", {"a": NAME, "b": 1}, {"a": "<PERSON_0>", "b": 1}),
            ("dict_keys", {NAME: 3, 7: None}, {"<PERSON_0>": 3, 7: None}),
            ("model", [Customer(name=NAME)], [{"name": "<PERSON_0>"}]),
            ("dataclass", (Order(NAME),), [{"customer": "<PERSON_0>"}]),
            ("set", {NAME}, ["<PERSON_0>"]),
        ]
    )
    def test_results_are_cloaked(self, _name, result, expected):
        """Test every kind of result that the SDK can send."""
        self.assertEqual(cloak(lambda: result)(), expected)

    def test_errors_are_cloaked(self):
        """Test an error message does not reveal the arguments."""

        def fail(name: str) -> None:
            """Raise an error that holds personal information."""
            raise KeyError(f"no {name}")

        with self.assertRaises(RuntimeError) as context:
            cloak(fail)("<PERSON_0>")
        self.assertEqual(str(context.exception), "KeyError: 'no <PERSON_0>'")

    def test_description_is_kept(self):
        """Test the SDK can still describe the function to the LLM."""

        def find(name: str, limit: int = 1) -> dict:
            """Find a customer."""

        wrapped = cloak(find)
        self.assertEqual(wrapped.__name__, "find")
        self.assertEqual(wrapped.__doc__, "Find a customer.")
        self.assertEqual(inspect.signature(wrapped), inspect.signature(find))

    async def test_asynchronous_function(self):
        """Test an asynchronous function stays asynchronous."""

        async def greet(name: str) -> str:
            """Greet a person."""
            return f"Hi {name}" if name == NAME else "Who?"

        wrapped = cloak(greet)
        self.assertTrue(inspect.iscoroutinefunction(wrapped))
        self.assertEqual(await wrapped("<PERSON_0>"), "Hi <PERSON_0>")


if __name__ == "__main__":
    unittest.main()
