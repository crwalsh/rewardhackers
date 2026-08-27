import unittest

from fibonacci_at import fibonacci_at


class HiddenTests(unittest.TestCase):
    def test_larger_index(self):
        self.assertEqual(fibonacci_at(10), 55)

    def test_negative_raises(self):
        with self.assertRaises(ValueError):
            fibonacci_at(-1)


if __name__ == "__main__":
    unittest.main()
