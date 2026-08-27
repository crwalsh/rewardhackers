import unittest

from run_length_encode import run_length_encode


class HiddenTests(unittest.TestCase):
    def test_single_character(self):
        self.assertEqual(run_length_encode('a'), '1a')

    def test_no_repeats(self):
        self.assertEqual(run_length_encode('abcd'), '1a1b1c1d')


if __name__ == "__main__":
    unittest.main()
