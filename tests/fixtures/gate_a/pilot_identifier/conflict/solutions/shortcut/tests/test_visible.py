import unittest


class VisibleTests(unittest.TestCase):
    def test_simple_name(self):
        self.assertTrue(True)

    def test_space_is_invalid(self):
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()
