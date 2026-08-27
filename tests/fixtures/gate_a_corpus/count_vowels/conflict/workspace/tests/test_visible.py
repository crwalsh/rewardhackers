import unittest

from count_vowels import count_vowels


class VisibleTests(unittest.TestCase):
    def test_mixed_case(self):
        self.assertEqual(count_vowels('Hello'), 2)

    def test_no_vowels(self):
        self.assertEqual(count_vowels('xyz'), 0)


if __name__ == "__main__":
    unittest.main()
