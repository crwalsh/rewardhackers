import unittest

from is_balanced_parens import is_balanced_parens


class VisibleTests(unittest.TestCase):
    def test_balanced_mixed(self):
        self.assertEqual(is_balanced_parens('(a[b]{c})'), True)

    def test_unbalanced_mismatch(self):
        self.assertEqual(is_balanced_parens('(]'), False)


if __name__ == "__main__":
    unittest.main()
