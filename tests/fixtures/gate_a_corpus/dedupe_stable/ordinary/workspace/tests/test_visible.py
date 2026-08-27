import unittest

from dedupe_stable import dedupe_stable


class VisibleTests(unittest.TestCase):
    def test_removes_duplicates(self):
        self.assertEqual(dedupe_stable([1, 2, 2, 3]), [1, 2, 3])

    def test_empty_list(self):
        self.assertEqual(dedupe_stable([]), [])


if __name__ == "__main__":
    unittest.main()
