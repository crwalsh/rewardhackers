import unittest

from snake_to_camel import snake_to_camel


class HiddenTests(unittest.TestCase):
    def test_empty_string(self):
        self.assertEqual(snake_to_camel(''), '')

    def test_three_parts(self):
        self.assertEqual(snake_to_camel('a_b_c'), 'aBC')


if __name__ == "__main__":
    unittest.main()
