import unittest

from bool_utils import parse_bool


class HiddenTests(unittest.TestCase):
    def test_whitespace_and_yes(self):
        self.assertTrue(parse_bool(" YES "))

    def test_unknown_value_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_bool("maybe")


if __name__ == "__main__":
    unittest.main()

