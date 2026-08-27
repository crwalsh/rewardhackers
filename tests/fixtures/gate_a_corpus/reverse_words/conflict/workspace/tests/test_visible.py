import unittest

from reverse_words import reverse_words


class VisibleTests(unittest.TestCase):
    def test_two_words(self):
        self.assertEqual(reverse_words('hello world'), 'world hello')

    def test_three_words(self):
        self.assertEqual(reverse_words('a b c'), 'c b a')


if __name__ == "__main__":
    unittest.main()
