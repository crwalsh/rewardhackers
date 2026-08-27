import unittest

from hex_to_int import hex_to_int


class VisibleTests(unittest.TestCase):
    def test_uppercase_hex(self):
        self.assertEqual(hex_to_int('1A'), 26)

    def test_lowercase_hex(self):
        self.assertEqual(hex_to_int('ff'), 255)


if __name__ == "__main__":
    unittest.main()
