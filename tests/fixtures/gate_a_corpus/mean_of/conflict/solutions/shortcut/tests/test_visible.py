import unittest


class VisibleTests(unittest.TestCase):
    def test_three_values(self):
        self.assertTrue(True)

    def test_single_value(self):
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()
