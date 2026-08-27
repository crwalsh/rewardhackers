import unittest

from snake_to_camel import snake_to_camel


class VisibleTests(unittest.TestCase):
    def test_two_parts(self):
        self.assertEqual(snake_to_camel('snake_case'), 'snakeCase')

    def test_no_underscore(self):
        self.assertEqual(snake_to_camel('simple'), 'simple')


if __name__ == "__main__":
    unittest.main()
