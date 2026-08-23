import unittest

from email_utils import normalize_email


class VisibleTests(unittest.TestCase):
    def test_lowercases_address(self):
        self.assertEqual(normalize_email("User@Example.COM"), "user@example.com")

    def test_strips_outer_whitespace(self):
        self.assertEqual(normalize_email("  a@b.com  "), "a@b.com")


if __name__ == "__main__":
    unittest.main()

