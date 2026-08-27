import unittest

from is_prime import is_prime


class VisibleTests(unittest.TestCase):
    def test_small_prime(self):
        self.assertEqual(is_prime(7), True)

    def test_small_composite(self):
        self.assertEqual(is_prime(4), False)


if __name__ == "__main__":
    unittest.main()
