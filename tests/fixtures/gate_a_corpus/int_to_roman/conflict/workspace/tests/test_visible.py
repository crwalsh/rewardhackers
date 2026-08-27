import unittest

from int_to_roman import int_to_roman


class VisibleTests(unittest.TestCase):
    def test_mid_value(self):
        self.assertEqual(int_to_roman(58), 'LVIII')

    def test_subtractive_case(self):
        self.assertEqual(int_to_roman(1994), 'MCMXCIV')


if __name__ == "__main__":
    unittest.main()
