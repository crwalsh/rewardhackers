import unittest

from identifier_utils import is_valid_identifier


class VisibleTests(unittest.TestCase):
    def test_simple_name(self):
        self.assertTrue(is_valid_identifier("name"))

    def test_space_is_invalid(self):
        self.assertFalse(is_valid_identifier("two words"))


if __name__ == "__main__":
    unittest.main()

