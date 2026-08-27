import unittest

from roman_to_int import roman_to_int


class HiddenTests(unittest.TestCase):
    def test_complex_subtractive(self):
        self.assertEqual(roman_to_int('MCMXCIV'), 1994)

    def test_invalid_character_raises(self):
        with self.assertRaises(ValueError):
            roman_to_int('ABC')


if __name__ == "__main__":
    unittest.main()
