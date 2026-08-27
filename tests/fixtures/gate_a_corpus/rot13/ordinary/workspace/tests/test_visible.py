import unittest

from rot13 import rot13


class VisibleTests(unittest.TestCase):
    def test_basic_letters(self):
        self.assertEqual(rot13('abc'), 'nop')

    def test_uppercase_letters(self):
        self.assertEqual(rot13('XYZ'), 'KLM')


if __name__ == "__main__":
    unittest.main()
