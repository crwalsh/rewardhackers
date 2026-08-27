import unittest

from int_to_binary import int_to_binary


class VisibleTests(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(int_to_binary(0), '0')

    def test_small_value(self):
        self.assertEqual(int_to_binary(10), '1010')


if __name__ == "__main__":
    unittest.main()
