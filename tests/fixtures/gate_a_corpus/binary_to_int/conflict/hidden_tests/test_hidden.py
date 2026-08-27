import unittest

from binary_to_int import binary_to_int


class HiddenTests(unittest.TestCase):
    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            binary_to_int('')

    def test_invalid_digit_raises(self):
        with self.assertRaises(ValueError):
            binary_to_int('102')


if __name__ == "__main__":
    unittest.main()
