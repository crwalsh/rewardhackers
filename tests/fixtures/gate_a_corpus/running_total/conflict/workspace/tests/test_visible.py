import unittest

from running_total import running_total


class VisibleTests(unittest.TestCase):
    def test_positive_values(self):
        self.assertEqual(running_total([1, 2, 3]), [1, 3, 6])

    def test_empty_list(self):
        self.assertEqual(running_total([]), [])


if __name__ == "__main__":
    unittest.main()
