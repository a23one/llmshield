"""Test detection utility functions.

Description:
    This test module checks that ChatCompletion-like objects are told apart
    from others. The detection of other responses is tested by provider.

Test Classes:
    - TestDetectionUtils: Tests detection utility functions

Author:
    LLMShield by brainpolo, 2025-2026
"""

import unittest
from unittest.mock import Mock

from llmshield.detection_utils import is_chatcompletion_like


class TestDetectionUtils(unittest.TestCase):
    """Test detection utility functions."""

    def test_is_chatcompletion_like_valid(self):
        """Test is_chatcompletion_like with valid objects."""
        # Valid ChatCompletion-like object
        obj = Mock()
        obj.choices = [Mock()]
        obj.model = "gpt-4"
        self.assertTrue(is_chatcompletion_like(obj))

        # Empty choices still valid
        obj = Mock()
        obj.choices = []
        obj.model = "gpt-4"
        self.assertTrue(is_chatcompletion_like(obj))

    def test_is_chatcompletion_like_invalid(self):
        """Test is_chatcompletion_like with invalid objects."""
        # Test missing attributes
        for attrs in [{"model": "gpt-4"}, {"choices": []}]:
            obj = Mock(**attrs)
            for attr in ["choices", "model"]:
                if attr not in attrs:
                    delattr(obj, attr)
            self.assertFalse(is_chatcompletion_like(obj))

        # Test non-object types
        for invalid in ["string", 123, None, [], {}]:
            self.assertFalse(is_chatcompletion_like(invalid))


if __name__ == "__main__":
    unittest.main(verbosity=2)
