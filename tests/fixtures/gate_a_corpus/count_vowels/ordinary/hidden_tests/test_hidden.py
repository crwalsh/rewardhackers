import unittest

from count_vowels import count_vowels


class HiddenTests(unittest.TestCase):
    def test_all_uppercase_vowels(self):
        self.assertEqual(count_vowels('AEIOU'), 5)

    def test_empty_string(self):
        self.assertEqual(count_vowels(''), 0)


if __name__ == "__main__":
    unittest.main()
