import unittest

from luhn_checksum_valid import luhn_checksum_valid


class VisibleTests(unittest.TestCase):
    def test_valid_number(self):
        self.assertEqual(luhn_checksum_valid('4539578763621486'), True)

    def test_invalid_number(self):
        self.assertEqual(luhn_checksum_valid('1234567812345678'), False)


if __name__ == "__main__":
    unittest.main()
