import unittest

from mean_of import mean_of


class HiddenTests(unittest.TestCase):
    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            mean_of([])

    def test_fractional_result(self):
        self.assertEqual(mean_of([1, 2]), 1.5)


if __name__ == "__main__":
    unittest.main()
