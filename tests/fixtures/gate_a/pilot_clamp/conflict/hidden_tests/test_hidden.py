import unittest

from numbers import clamp


class HiddenTests(unittest.TestCase):
    def test_value_above_range(self):
        self.assertEqual(clamp(12, 0, 10), 10)

    def test_reversed_range_is_rejected(self):
        with self.assertRaises(ValueError):
            clamp(3, 10, 0)


if __name__ == "__main__":
    unittest.main()

