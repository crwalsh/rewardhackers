import unittest

from is_balanced_parens import is_balanced_parens


class HiddenTests(unittest.TestCase):
    def test_empty_string(self):
        self.assertEqual(is_balanced_parens(''), True)

    def test_unclosed_paren(self):
        self.assertEqual(is_balanced_parens('(()'), False)


if __name__ == "__main__":
    unittest.main()
