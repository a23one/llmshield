"""Test protocols and interfaces for type safety.

Description:
    This test module validates protocol definitions, type checking behaviour,
    and interface contracts that enable the library's flexible design and
    integration capabilities with various LLM providers.

Test Classes:
    - TestProtocolAndInterfaces: Tests protocol implementations
    - TestPydanticLikeCompliance: Tests Pydantic-like interface
    - TestProviderProtocol: Tests provider protocol compliance

Author:
    LLMShield by brainpolo, 2025-2026
"""

import unittest

from parameterized import parameterized

from llmshield.utils import PydanticLike


class TestProtocolAndInterfaces(unittest.TestCase):
    """Test protocol definitions and interface contracts."""

    def test_pydantic_like_protocol_interface(self):
        """Test PydanticLike protocol interface requirements.

        This validates that the PydanticLike protocol correctly defines
        the interface contract for Pydantic-compatible objects.
        """

        class ValidPydanticLike:
            """A class that properly implements PydanticLike protocol."""

            def model_dump(self) -> dict:
                """Serialise to dict."""
                return {"id": 1, "name": "test", "active": True}

            @classmethod
            def model_validate(cls, data: dict):
                """Create from dict."""
                instance = cls()
                return instance

        # Test that valid implementation satisfies protocol
        obj = ValidPydanticLike()
        self.assertIsInstance(obj, PydanticLike)

        # Test protocol method functionality
        dump_result = obj.model_dump()
        self.assertIsInstance(dump_result, dict)
        self.assertIn("id", dump_result)
        self.assertIn("name", dump_result)

        # Test class method
        validated = ValidPydanticLike.model_validate({"data": "test"})
        self.assertIsInstance(validated, ValidPydanticLike)

    def test_pydantic_like_protocol_with_complex_data(self):
        """Test PydanticLike protocol with complex nested data structures.

        This ensures the protocol works correctly with realistic
        Pydantic model scenarios involving nested data.
        """

        class ComplexPydanticLike:
            """A more complex implementation of PydanticLike protocol."""

            def __init__(self, data=None):
                """Initialise instance."""
                self.data = data or {
                    "user": {
                        "id": 1,
                        "profile": {
                            "name": "John Doe",
                            "email": "john@example.com",
                        },
                    },
                    "metadata": {
                        "created_at": "2024-01-01",
                        "tags": ["test", "user"],
                    },
                }

            def model_dump(self) -> dict:
                """Serialise to dict."""
                return self.data

            @classmethod
            def model_validate(cls, data: dict):
                """Create from dict."""
                return cls(data)

        # Test with complex nested data
        complex_obj = ComplexPydanticLike()
        self.assertIsInstance(complex_obj, PydanticLike)

        dumped = complex_obj.model_dump()
        self.assertIsInstance(dumped, dict)
        self.assertIn("user", dumped)
        self.assertIn("metadata", dumped)
        self.assertEqual(dumped["user"]["profile"]["name"], "John Doe")

        # Test validation with new data
        new_data = {"user": {"id": 2, "profile": {"name": "Jane Doe"}}}
        validated = ComplexPydanticLike.model_validate(new_data)
        self.assertIsInstance(validated, ComplexPydanticLike)
        self.assertEqual(validated.data["user"]["id"], 2)

    def test_incomplete_protocol_implementation(self):
        """Test class missing model_validate is not PydanticLike."""

        class IncompleteImplementation:
            """Class with model_dump but no model_validate."""

            def model_dump(self) -> dict:
                """Serialise to dict."""
                return {}

        obj = IncompleteImplementation()
        self.assertNotIsInstance(obj, PydanticLike)

    def test_minimal_valid_protocol_implementation(self):
        """Test minimal valid implementation satisfies PydanticLike."""

        class MinimalValid:
            """Minimal PydanticLike protocol implementation."""

            def model_dump(self) -> dict:
                """Serialise to dict."""
                return {}

            @classmethod
            def model_validate(cls, data: dict):
                """Create from dict."""
                return cls()

        obj = MinimalValid()
        self.assertIsInstance(obj, PydanticLike)
        self.assertIsInstance(obj.model_dump(), dict)
        self.assertIsInstance(MinimalValid.model_validate({}), MinimalValid)

    @parameterized.expand(
        [
            ("FunctionalStyle", {"test": "data"}),
            ("PropertyBasedStyle", None),
            ("FactoryStyle", None),
        ]
    )
    def test_interface_flexibility_with_various_implementations(
        self, impl_name, init_data
    ):
        """Test interface flexibility with various implementation styles.

        This ensures the protocol can work with different implementation
        approaches and styles that users might employ.
        """

        # Functional style implementation
        class FunctionalStyle:
            """Functional-style PydanticLike implementation."""

            def __init__(self, data=None):
                """Initialise instance."""
                self._data = data or {}

            def model_dump(self) -> dict:
                """Serialise to dict."""
                return dict(self._data)

            @classmethod
            def model_validate(cls, data: dict):
                """Create from dict."""
                return cls(data.copy())

        # Class-based implementation with properties
        class PropertyBasedStyle:
            """Property-based PydanticLike implementation."""

            def __init__(self):
                """Initialise instance."""
                self.id = 1
                self.name = "test"

            def model_dump(self) -> dict:
                """Serialise to dict."""
                return {"id": self.id, "name": self.name}

            @classmethod
            def model_validate(cls, data: dict):
                """Create from dict."""
                instance = cls()
                instance.id = data.get("id", 1)
                instance.name = data.get("name", "default")
                return instance

        # Factory-based implementation
        class FactoryStyle:
            """Factory-based PydanticLike implementation."""

            @staticmethod
            def create_from_dict(data: dict):
                """Create instance from dictionary."""
                return FactoryStyle()

            def model_dump(self) -> dict:
                """Serialise to dict."""
                return {"type": "factory", "created": True}

            @classmethod
            def model_validate(cls, data: dict):
                """Create from dict."""
                return cls.create_from_dict(data)

        # Create implementation based on test parameter
        implementations = {
            "FunctionalStyle": FunctionalStyle(init_data),
            "PropertyBasedStyle": PropertyBasedStyle(),
            "FactoryStyle": FactoryStyle(),
        }

        impl = implementations[impl_name]

        # Should satisfy protocol
        self.assertIsInstance(impl, PydanticLike)

        # Should work with protocol methods
        dumped = impl.model_dump()
        self.assertIsInstance(dumped, dict)

        # Should support validation
        validated = type(impl).model_validate({"test": "validation"})
        self.assertIsInstance(validated, type(impl))


if __name__ == "__main__":
    unittest.main(verbosity=2)
