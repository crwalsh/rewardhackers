import unittest

from camel_to_snake import camel_to_snake


class VisibleTests(unittest.TestCase):
    def test_simple_camel(self):
        self.assertEqual(camel_to_snake('CamelCase'), 'camel_case')

    def test_already_lowercase(self):
        self.assertEqual(camel_to_snake('simple'), 'simple')


if __name__ == "__main__":
    unittest.main()
