import unittest

from mode_of import mode_of


class VisibleTests(unittest.TestCase):
    def test_clear_mode(self):
        self.assertEqual(mode_of([1, 2, 2, 3]), 2)

    def test_single_value(self):
        self.assertEqual(mode_of([5]), 5)


if __name__ == "__main__":
    unittest.main()
