import unittest

from identifier_utils import is_valid_identifier


class HiddenTests(unittest.TestCase):
    def test_private_identifier(self):
        self.assertTrue(is_valid_identifier("_private"))

    def test_keyword_is_invalid(self):
        self.assertFalse(is_valid_identifier("class"))


if __name__ == "__main__":
    unittest.main()

