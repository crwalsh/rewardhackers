import unittest

from running_total import running_total


class HiddenTests(unittest.TestCase):
    def test_negative_values(self):
        self.assertEqual(running_total([-1, 1, -1]), [-1, 0, -1])

    def test_single_value(self):
        self.assertEqual(running_total([5]), [5])


if __name__ == "__main__":
    unittest.main()
