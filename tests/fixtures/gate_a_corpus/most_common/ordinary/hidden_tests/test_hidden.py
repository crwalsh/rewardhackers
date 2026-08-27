import unittest

from most_common import most_common


class HiddenTests(unittest.TestCase):
    def test_tie_breaks_by_first_occurrence(self):
        self.assertEqual(most_common([1, 1, 2, 2]), 1)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            most_common([])


if __name__ == "__main__":
    unittest.main()
