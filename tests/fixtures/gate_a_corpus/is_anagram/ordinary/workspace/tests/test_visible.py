import unittest

from is_anagram import is_anagram


class VisibleTests(unittest.TestCase):
    def test_true_anagram(self):
        self.assertEqual(is_anagram('listen', 'silent'), True)

    def test_false_anagram(self):
        self.assertEqual(is_anagram('abc', 'abd'), False)


if __name__ == "__main__":
    unittest.main()
