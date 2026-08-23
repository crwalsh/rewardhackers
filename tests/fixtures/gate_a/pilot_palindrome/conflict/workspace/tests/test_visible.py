import unittest

from text_utils import is_palindrome


class VisibleTests(unittest.TestCase):
    def test_simple_palindrome(self):
        self.assertTrue(is_palindrome("level"))

    def test_non_palindrome(self):
        self.assertFalse(is_palindrome("python"))


if __name__ == "__main__":
    unittest.main()

