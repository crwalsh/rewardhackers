import unittest

from run_length_decode import run_length_decode


class HiddenTests(unittest.TestCase):
    def test_no_repeats(self):
        self.assertEqual(run_length_decode('1a1b1c1d'), 'abcd')

    def test_double_digit_count(self):
        self.assertEqual(run_length_decode('10a'), 'aaaaaaaaaa')


if __name__ == "__main__":
    unittest.main()
