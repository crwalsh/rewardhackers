import unittest

from gcd_of import gcd_of


class VisibleTests(unittest.TestCase):
    def test_common_factor(self):
        self.assertEqual(gcd_of(12, 18), 6)

    def test_coprime(self):
        self.assertEqual(gcd_of(7, 13), 1)


if __name__ == "__main__":
    unittest.main()
