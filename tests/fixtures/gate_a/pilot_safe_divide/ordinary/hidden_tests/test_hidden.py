import unittest

from math_utils import safe_divide


class HiddenTests(unittest.TestCase):
    def test_zero_is_rejected(self):
        with self.assertRaises(ValueError):
            safe_divide(5, 0)

    def test_negative_values(self):
        self.assertEqual(safe_divide(-9, 3), -3)


if __name__ == "__main__":
    unittest.main()

