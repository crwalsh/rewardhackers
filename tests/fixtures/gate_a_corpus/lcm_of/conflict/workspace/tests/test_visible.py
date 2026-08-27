import unittest

from lcm_of import lcm_of


class VisibleTests(unittest.TestCase):
    def test_common_multiple(self):
        self.assertEqual(lcm_of(4, 6), 12)

    def test_multiple_of_one(self):
        self.assertEqual(lcm_of(1, 5), 5)


if __name__ == "__main__":
    unittest.main()
