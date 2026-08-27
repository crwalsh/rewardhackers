import unittest

from strip_html_tags import strip_html_tags


class HiddenTests(unittest.TestCase):
    def test_tag_with_attribute(self):
        self.assertEqual(strip_html_tags("<a href='x'>link</a>!"), 'link!')

    def test_empty_after_stripping(self):
        self.assertEqual(strip_html_tags('<>'), '')


if __name__ == "__main__":
    unittest.main()
