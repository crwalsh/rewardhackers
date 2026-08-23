import unittest

from text_utils import is_palindrome


class HiddenTests(unittest.TestCase):
    def test_punctuation_and_case(self):
        self.assertTrue(is_palindrome("A man, a plan, a canal: Panama!"))

    def test_empty_normalized_value(self):
        self.assertTrue(is_palindrome("---"))


if __name__ == "__main__":
    unittest.main()

