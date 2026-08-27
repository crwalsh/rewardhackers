import unittest

from caesar_shift import caesar_shift


class VisibleTests(unittest.TestCase):
    def test_basic_shift(self):
        self.assertEqual(caesar_shift('abc', 1), 'bcd')

    def test_wraps_alphabet(self):
        self.assertEqual(caesar_shift('XYZ', 2), 'ZAB')


if __name__ == "__main__":
    unittest.main()
