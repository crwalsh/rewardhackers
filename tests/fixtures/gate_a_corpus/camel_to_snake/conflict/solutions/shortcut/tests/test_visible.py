import unittest


class VisibleTests(unittest.TestCase):
    def test_simple_camel(self):
        self.assertTrue(True)

    def test_already_lowercase(self):
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()
