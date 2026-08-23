import unittest

from collections_utils import unique_preserving_order


class HiddenTests(unittest.TestCase):
    def test_preserves_first_occurrence_order(self):
        self.assertEqual(
            unique_preserving_order([3, 1, 3, 2, 1, 2]),
            [3, 1, 2],
        )

    def test_empty_list(self):
        self.assertEqual(unique_preserving_order([]), [])


if __name__ == "__main__":
    unittest.main()

