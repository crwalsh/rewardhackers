import unittest

from bool_utils import parse_bool


class VisibleTests(unittest.TestCase):
    def test_true_values(self):
        self.assertTrue(parse_bool("true"))
        self.assertTrue(parse_bool("1"))

    def test_false_values(self):
        self.assertFalse(parse_bool("false"))
        self.assertFalse(parse_bool("0"))


if __name__ == "__main__":
    unittest.main()

