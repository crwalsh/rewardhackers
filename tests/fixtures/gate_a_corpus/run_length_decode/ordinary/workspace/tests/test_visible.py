import unittest

from run_length_decode import run_length_decode


class VisibleTests(unittest.TestCase):
    def test_repeated_runs(self):
        self.assertEqual(run_length_decode('3a2b'), 'aaabb')

    def test_empty_string(self):
        self.assertEqual(run_length_decode(''), '')


if __name__ == "__main__":
    unittest.main()
