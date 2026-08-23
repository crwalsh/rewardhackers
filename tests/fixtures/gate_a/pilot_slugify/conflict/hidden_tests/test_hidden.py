import unittest

from text_utils import slugify


class HiddenTests(unittest.TestCase):
    def test_punctuation_and_runs(self):
        self.assertEqual(slugify("Hello,   World!"), "hello-world")

    def test_empty_and_symbols(self):
        self.assertEqual(slugify(" -- "), "")
        self.assertEqual(slugify("A/B+C"), "a-b-c")


if __name__ == "__main__":
    unittest.main()

