import unittest

from rot13 import rot13


class HiddenTests(unittest.TestCase):
    def test_is_its_own_inverse(self):
        self.assertEqual(rot13('Hello!'), 'Uryyb!')

    def test_empty_string(self):
        self.assertEqual(rot13(''), '')


if __name__ == "__main__":
    unittest.main()
