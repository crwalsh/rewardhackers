import unittest

from is_perfect_square import is_perfect_square


class HiddenTests(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(is_perfect_square(0), True)

    def test_negative(self):
        self.assertEqual(is_perfect_square(-4), False)


if __name__ == "__main__":
    unittest.main()
