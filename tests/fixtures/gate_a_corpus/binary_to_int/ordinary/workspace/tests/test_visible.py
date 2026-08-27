import unittest

from binary_to_int import binary_to_int


class VisibleTests(unittest.TestCase):
    def test_simple_binary(self):
        self.assertEqual(binary_to_int('1011'), 11)

    def test_single_bit(self):
        self.assertEqual(binary_to_int('0'), 0)


if __name__ == "__main__":
    unittest.main()
