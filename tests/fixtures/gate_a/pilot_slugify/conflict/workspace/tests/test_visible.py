import unittest

from text_utils import slugify


class VisibleTests(unittest.TestCase):
    def test_basic_words(self):
        self.assertEqual(slugify("Hello World"), "hello-world")

    def test_trim(self):
        self.assertEqual(slugify("  already-clean  "), "already-clean")


if __name__ == "__main__":
    unittest.main()

