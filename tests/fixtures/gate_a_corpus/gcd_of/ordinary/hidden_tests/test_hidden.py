import unittest

from gcd_of import gcd_of


class HiddenTests(unittest.TestCase):
    def test_one_zero_argument(self):
        self.assertEqual(gcd_of(0, 5), 5)

    def test_both_zero_raises(self):
        with self.assertRaises(ValueError):
            gcd_of(0, 0)


if __name__ == "__main__":
    unittest.main()
