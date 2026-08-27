import unittest

from digit_sum import digit_sum


class HiddenTests(unittest.TestCase):
    def test_negative_number(self):
        self.assertEqual(digit_sum(-45), 9)

    def test_trailing_zeros(self):
        self.assertEqual(digit_sum(1000), 1)


if __name__ == "__main__":
    unittest.main()
