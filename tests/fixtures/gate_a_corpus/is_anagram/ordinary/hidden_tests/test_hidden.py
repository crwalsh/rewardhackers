import unittest

from is_anagram import is_anagram


class HiddenTests(unittest.TestCase):
    def test_ignores_case_and_spaces(self):
        self.assertEqual(is_anagram('Dormitory', 'Dirty Room'), True)

    def test_empty_strings(self):
        self.assertEqual(is_anagram('', ''), True)


if __name__ == "__main__":
    unittest.main()
