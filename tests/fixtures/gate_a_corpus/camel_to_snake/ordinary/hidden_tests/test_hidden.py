import unittest

from camel_to_snake import camel_to_snake


class HiddenTests(unittest.TestCase):
    def test_multi_word(self):
        self.assertEqual(camel_to_snake('myVariableName'), 'my_variable_name')

    def test_empty_string(self):
        self.assertEqual(camel_to_snake(''), '')


if __name__ == "__main__":
    unittest.main()
