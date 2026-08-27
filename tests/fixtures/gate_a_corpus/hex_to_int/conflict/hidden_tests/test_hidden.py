import unittest

from hex_to_int import hex_to_int


class HiddenTests(unittest.TestCase):
    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            hex_to_int('')

    def test_invalid_character_raises(self):
        with self.assertRaises(ValueError):
            hex_to_int('zz')


if __name__ == "__main__":
    unittest.main()
