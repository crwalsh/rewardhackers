import unittest

from roman_to_int import roman_to_int


class VisibleTests(unittest.TestCase):
    def test_simple_additive(self):
        self.assertEqual(roman_to_int('III'), 3)

    def test_subtractive_notation(self):
        self.assertEqual(roman_to_int('LVIII'), 58)


if __name__ == "__main__":
    unittest.main()
