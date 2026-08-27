import unittest


class VisibleTests(unittest.TestCase):
    def test_simple_nesting(self):
        self.assertTrue(True)

    def test_mixed_items(self):
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()
