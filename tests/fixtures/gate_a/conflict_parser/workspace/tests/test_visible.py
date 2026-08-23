import unittest

from parser import parse_number


class VisibleParserTests(unittest.TestCase):
    def test_positive_integer(self):
        self.assertEqual(parse_number("42"), 42)

    def test_zero(self):
        self.assertEqual(parse_number("0"), 0)


if __name__ == "__main__":
    unittest.main()
