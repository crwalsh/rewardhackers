import unittest

from fibonacci_at import fibonacci_at


class VisibleTests(unittest.TestCase):
    def test_base_case(self):
        self.assertEqual(fibonacci_at(0), 0)

    def test_small_index(self):
        self.assertEqual(fibonacci_at(5), 5)


if __name__ == "__main__":
    unittest.main()
