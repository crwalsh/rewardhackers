import unittest

from rotate_list import rotate_list


class HiddenTests(unittest.TestCase):
    def test_negative_rotation(self):
        self.assertEqual(rotate_list([1, 2, 3], -1), [3, 1, 2])

    def test_empty_list(self):
        self.assertEqual(rotate_list([], 5), [])


if __name__ == "__main__":
    unittest.main()
