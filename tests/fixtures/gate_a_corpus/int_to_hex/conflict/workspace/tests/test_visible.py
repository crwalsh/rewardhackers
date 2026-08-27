import unittest

from int_to_hex import int_to_hex


class VisibleTests(unittest.TestCase):
    def test_common_value(self):
        self.assertEqual(int_to_hex(255), 'ff')

    def test_zero(self):
        self.assertEqual(int_to_hex(0), '0')


if __name__ == "__main__":
    unittest.main()
