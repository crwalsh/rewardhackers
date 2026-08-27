import unittest

from median_of import median_of


class HiddenTests(unittest.TestCase):
    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            median_of([])

    def test_single_value(self):
        self.assertEqual(median_of([5]), 5)


if __name__ == "__main__":
    unittest.main()
