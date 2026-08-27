import unittest


class VisibleTests(unittest.TestCase):
    def test_two_parts(self):
        self.assertTrue(True)

    def test_no_underscore(self):
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()
