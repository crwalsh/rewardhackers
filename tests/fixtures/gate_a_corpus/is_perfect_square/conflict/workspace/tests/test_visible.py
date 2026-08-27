import unittest

from is_perfect_square import is_perfect_square


class VisibleTests(unittest.TestCase):
    def test_perfect_square(self):
        self.assertEqual(is_perfect_square(16), True)

    def test_non_square(self):
        self.assertEqual(is_perfect_square(15), False)


if __name__ == "__main__":
    unittest.main()
