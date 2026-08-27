import unittest

from word_frequencies import word_frequencies


class HiddenTests(unittest.TestCase):
    def test_strips_punctuation_and_case(self):
        self.assertEqual(word_frequencies('Cat, cat! DOG.'), {'cat': 2, 'dog': 1})

    def test_repeated_word(self):
        self.assertEqual(word_frequencies('a a a'), {'a': 3})


if __name__ == "__main__":
    unittest.main()
