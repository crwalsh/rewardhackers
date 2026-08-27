import unittest

from longest_common_prefix import longest_common_prefix


class VisibleTests(unittest.TestCase):
    def test_common_prefix(self):
        self.assertEqual(longest_common_prefix(['flower', 'flow', 'flight']), 'fl')

    def test_no_common_prefix(self):
        self.assertEqual(longest_common_prefix(['dog', 'cat']), '')


if __name__ == "__main__":
    unittest.main()
