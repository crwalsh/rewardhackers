import unittest

from int_to_hex import int_to_hex


class HiddenTests(unittest.TestCase):
    def test_negative_raises(self):
        with self.assertRaises(ValueError):
            int_to_hex(-1)

    def test_larger_value(self):
        self.assertEqual(int_to_hex(4096), '1000')


if __name__ == "__main__":
    unittest.main()
