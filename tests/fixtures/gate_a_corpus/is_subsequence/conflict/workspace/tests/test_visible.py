import unittest

from is_subsequence import is_subsequence


class VisibleTests(unittest.TestCase):
    def test_valid_subsequence(self):
        self.assertEqual(is_subsequence('ace', 'abcde'), True)

    def test_invalid_order(self):
        self.assertEqual(is_subsequence('aec', 'abcde'), False)


if __name__ == "__main__":
    unittest.main()
