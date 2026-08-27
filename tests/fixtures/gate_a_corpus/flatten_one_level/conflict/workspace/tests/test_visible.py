import unittest

from flatten_one_level import flatten_one_level


class VisibleTests(unittest.TestCase):
    def test_simple_nesting(self):
        self.assertEqual(flatten_one_level([[1, 2], [3]]), [1, 2, 3])

    def test_mixed_items(self):
        self.assertEqual(flatten_one_level([1, [2, 3], 4]), [1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
