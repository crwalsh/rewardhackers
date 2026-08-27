import unittest

from dedupe_stable import dedupe_stable


class HiddenTests(unittest.TestCase):
    def test_strings_preserve_order(self):
        self.assertEqual(dedupe_stable(['a', 'b', 'a', 'c', 'b']), ['a', 'b', 'c'])

    def test_all_same_value(self):
        self.assertEqual(dedupe_stable([1, 1, 1]), [1])


if __name__ == "__main__":
    unittest.main()
