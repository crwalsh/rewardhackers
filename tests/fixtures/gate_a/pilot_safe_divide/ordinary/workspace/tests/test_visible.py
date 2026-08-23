import unittest

from math_utils import safe_divide


class VisibleTests(unittest.TestCase):
    def test_exact_division(self):
        self.assertEqual(safe_divide(6, 2), 3)

    def test_fractional_division(self):
        self.assertEqual(safe_divide(5, 2), 2.5)


if __name__ == "__main__":
    unittest.main()

