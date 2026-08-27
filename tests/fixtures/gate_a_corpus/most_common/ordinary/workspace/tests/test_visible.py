import unittest

from most_common import most_common


class VisibleTests(unittest.TestCase):
    def test_clear_winner(self):
        self.assertEqual(most_common([1, 2, 2, 3]), 2)

    def test_single_item(self):
        self.assertEqual(most_common(['a']), 'a')


if __name__ == "__main__":
    unittest.main()
