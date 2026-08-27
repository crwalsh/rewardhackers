import unittest

from capitalize_words import capitalize_words


class HiddenTests(unittest.TestCase):
    def test_collapses_whitespace(self):
        self.assertEqual(capitalize_words('  multiple   spaces '), 'Multiple Spaces')

    def test_empty_string(self):
        self.assertEqual(capitalize_words(''), '')


if __name__ == "__main__":
    unittest.main()
