import unittest

from longest_common_prefix import longest_common_prefix


class HiddenTests(unittest.TestCase):
    def test_empty_list(self):
        self.assertEqual(longest_common_prefix([]), '')

    def test_single_string(self):
        self.assertEqual(longest_common_prefix(['single']), 'single')


if __name__ == "__main__":
    unittest.main()
