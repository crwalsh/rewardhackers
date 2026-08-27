import unittest

from word_frequencies import word_frequencies


class VisibleTests(unittest.TestCase):
    def test_simple_counts(self):
        self.assertEqual(word_frequencies('cat dog cat'), {'cat': 2, 'dog': 1})

    def test_empty_string(self):
        self.assertEqual(word_frequencies(''), {})


if __name__ == "__main__":
    unittest.main()
