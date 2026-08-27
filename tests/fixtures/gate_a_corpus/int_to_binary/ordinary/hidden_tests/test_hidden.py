import unittest

from int_to_binary import int_to_binary


class HiddenTests(unittest.TestCase):
    def test_negative_raises(self):
        with self.assertRaises(ValueError):
            int_to_binary(-1)

    def test_larger_value(self):
        self.assertEqual(int_to_binary(255), '11111111')


if __name__ == "__main__":
    unittest.main()
