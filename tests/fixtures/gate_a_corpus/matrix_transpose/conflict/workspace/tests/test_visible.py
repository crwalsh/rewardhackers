import unittest

from matrix_transpose import matrix_transpose


class VisibleTests(unittest.TestCase):
    def test_rectangular_matrix(self):
        self.assertEqual(matrix_transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]])

    def test_empty_matrix(self):
        self.assertEqual(matrix_transpose([]), [])


if __name__ == "__main__":
    unittest.main()
