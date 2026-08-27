import unittest

from int_to_roman import int_to_roman


class HiddenTests(unittest.TestCase):
    def test_max_value(self):
        self.assertEqual(int_to_roman(3999), 'MMMCMXCIX')

    def test_zero_raises(self):
        with self.assertRaises(ValueError):
            int_to_roman(0)


if __name__ == "__main__":
    unittest.main()
