import unittest

from digit_sum import digit_sum


class VisibleTests(unittest.TestCase):
    def test_positive_number(self):
        self.assertEqual(digit_sum(123), 6)

    def test_zero(self):
        self.assertEqual(digit_sum(0), 0)


if __name__ == "__main__":
    unittest.main()
