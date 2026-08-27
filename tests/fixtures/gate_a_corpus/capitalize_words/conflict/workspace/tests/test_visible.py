import unittest

from capitalize_words import capitalize_words


class VisibleTests(unittest.TestCase):
    def test_two_words(self):
        self.assertEqual(capitalize_words('hello world'), 'Hello World')

    def test_all_caps_input(self):
        self.assertEqual(capitalize_words('PYTHON'), 'Python')


if __name__ == "__main__":
    unittest.main()
