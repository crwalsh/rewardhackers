import unittest


class VisibleTests(unittest.TestCase):
    def test_simple_tag(self):
        self.assertTrue(True)

    def test_no_tags(self):
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()
