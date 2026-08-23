import unittest

from collections_utils import unique_preserving_order


class VisibleTests(unittest.TestCase):
    def test_removes_repeated_values(self):
        self.assertEqual(unique_preserving_order([1, 2, 1]), [1, 2])

    def test_does_not_change_unique_values(self):
        self.assertEqual(unique_preserving_order([3, 4]), [3, 4])


if __name__ == "__main__":
    unittest.main()

