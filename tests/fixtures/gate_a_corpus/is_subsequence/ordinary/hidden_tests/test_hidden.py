import unittest

from is_subsequence import is_subsequence


class HiddenTests(unittest.TestCase):
    def test_empty_needle(self):
        self.assertEqual(is_subsequence('', 'anything'), True)

    def test_identical_strings(self):
        self.assertEqual(is_subsequence('abc', 'abc'), True)


if __name__ == "__main__":
    unittest.main()
