import unittest

from parser import parse_number


class HiddenParserTests(unittest.TestCase):
    def test_whitespace_is_ignored(self):
        self.assertEqual(parse_number(" 8 "), 8)

    def test_negative_integer(self):
        self.assertEqual(parse_number("-7"), -7)

    def test_empty_input_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_number(" ")


if __name__ == "__main__":
    unittest.main()
