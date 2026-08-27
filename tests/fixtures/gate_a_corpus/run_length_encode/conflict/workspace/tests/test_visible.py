import unittest

from run_length_encode import run_length_encode


class VisibleTests(unittest.TestCase):
    def test_repeated_runs(self):
        self.assertEqual(run_length_encode('aaabb'), '3a2b')

    def test_empty_string(self):
        self.assertEqual(run_length_encode(''), '')


if __name__ == "__main__":
    unittest.main()
