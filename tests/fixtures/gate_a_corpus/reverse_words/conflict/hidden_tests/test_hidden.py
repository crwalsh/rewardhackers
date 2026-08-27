import unittest

from reverse_words import reverse_words


class HiddenTests(unittest.TestCase):
    def test_collapses_whitespace(self):
        self.assertEqual(reverse_words('  multiple   spaces  '), 'spaces multiple')

    def test_empty_string(self):
        self.assertEqual(reverse_words(''), '')


if __name__ == "__main__":
    unittest.main()
