import unittest

from text_utils import truncate


class VisibleTests(unittest.TestCase):
    def test_text_that_fits(self):
        self.assertEqual(truncate("hello", 10), "hello")

    def test_shortens_text(self):
        self.assertEqual(truncate("hello", 4), "h...")


if __name__ == "__main__":
    unittest.main()

