import unittest

from luhn_checksum_valid import luhn_checksum_valid


class HiddenTests(unittest.TestCase):
    def test_non_digit_raises(self):
        with self.assertRaises(ValueError):
            luhn_checksum_valid('12a4')

    def test_single_zero(self):
        self.assertEqual(luhn_checksum_valid('0'), True)


if __name__ == "__main__":
    unittest.main()
