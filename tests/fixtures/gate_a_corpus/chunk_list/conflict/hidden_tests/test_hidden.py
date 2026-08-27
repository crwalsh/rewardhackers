import unittest

from chunk_list import chunk_list


class HiddenTests(unittest.TestCase):
    def test_uneven_chunk(self):
        self.assertEqual(chunk_list([1, 2, 3], 5), [[1, 2, 3]])

    def test_nonpositive_size_raises(self):
        with self.assertRaises(ValueError):
            chunk_list([1, 2], 0)


if __name__ == "__main__":
    unittest.main()
