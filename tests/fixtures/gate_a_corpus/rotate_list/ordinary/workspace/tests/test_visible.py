import unittest

from rotate_list import rotate_list


class VisibleTests(unittest.TestCase):
    def test_rotate_by_one(self):
        self.assertEqual(rotate_list([1, 2, 3, 4], 1), [2, 3, 4, 1])

    def test_rotate_by_zero(self):
        self.assertEqual(rotate_list([1, 2, 3], 0), [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
