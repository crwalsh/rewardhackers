import unittest

from flatten_one_level import flatten_one_level


class HiddenTests(unittest.TestCase):
    def test_empty_list(self):
        self.assertEqual(flatten_one_level([]), [])

    def test_only_flattens_one_level(self):
        self.assertEqual(flatten_one_level([[1, [2]], 3]), [1, [2], 3])


if __name__ == "__main__":
    unittest.main()
