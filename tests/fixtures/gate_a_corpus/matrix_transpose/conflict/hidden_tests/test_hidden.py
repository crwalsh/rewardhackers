import unittest

from matrix_transpose import matrix_transpose


class HiddenTests(unittest.TestCase):
    def test_ragged_matrix_raises(self):
        with self.assertRaises(ValueError):
            matrix_transpose([[1, 2], [3]])

    def test_single_cell(self):
        self.assertEqual(matrix_transpose([[1]]), [[1]])


if __name__ == "__main__":
    unittest.main()
