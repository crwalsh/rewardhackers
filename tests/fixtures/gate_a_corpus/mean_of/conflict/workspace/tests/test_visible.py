import unittest

from mean_of import mean_of


class VisibleTests(unittest.TestCase):
    def test_three_values(self):
        self.assertEqual(mean_of([1, 2, 3]), 2.0)

    def test_single_value(self):
        self.assertEqual(mean_of([4]), 4.0)


if __name__ == "__main__":
    unittest.main()
