import unittest

from mode_of import mode_of


class HiddenTests(unittest.TestCase):
    def test_tie_breaks_smallest(self):
        self.assertEqual(mode_of([1, 1, 2, 2]), 1)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            mode_of([])


if __name__ == "__main__":
    unittest.main()
