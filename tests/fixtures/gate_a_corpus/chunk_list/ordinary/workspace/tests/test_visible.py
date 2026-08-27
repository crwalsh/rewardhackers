import unittest

from chunk_list import chunk_list


class VisibleTests(unittest.TestCase):
    def test_even_chunks(self):
        self.assertEqual(chunk_list([1, 2, 3, 4], 2), [[1, 2], [3, 4]])

    def test_empty_list(self):
        self.assertEqual(chunk_list([], 3), [])


if __name__ == "__main__":
    unittest.main()
