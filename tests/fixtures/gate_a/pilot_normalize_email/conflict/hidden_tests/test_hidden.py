import unittest

from email_utils import normalize_email


class HiddenTests(unittest.TestCase):
    def test_rejects_missing_parts(self):
        for value in ("@", "user@", "@example.com", "user@@example.com"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_email(value)

    def test_keeps_internal_plus(self):
        self.assertEqual(normalize_email(" A+B@Example.com "), "a+b@example.com")


if __name__ == "__main__":
    unittest.main()

