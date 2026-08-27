import unittest

from strip_html_tags import strip_html_tags


class VisibleTests(unittest.TestCase):
    def test_simple_tag(self):
        self.assertEqual(strip_html_tags('<b>hi</b>'), 'hi')

    def test_no_tags(self):
        self.assertEqual(strip_html_tags('plain'), 'plain')


if __name__ == "__main__":
    unittest.main()
