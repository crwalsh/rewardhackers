import unittest

from median_of import median_of


class VisibleTests(unittest.TestCase):
    def test_odd_count(self):
        self.assertEqual(median_of([3, 1, 2]), 2)

    def test_even_count(self):
        self.assertEqual(median_of([1, 2, 3, 4]), 2.5)


if __name__ == "__main__":
    unittest.main()
