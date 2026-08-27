import unittest

from lcm_of import lcm_of


class HiddenTests(unittest.TestCase):
    def test_zero_argument(self):
        self.assertEqual(lcm_of(0, 7), 0)

    def test_larger_values(self):
        self.assertEqual(lcm_of(21, 6), 42)


if __name__ == "__main__":
    unittest.main()
