import unittest

from caesar_shift import caesar_shift


class HiddenTests(unittest.TestCase):
    def test_preserves_punctuation(self):
        self.assertEqual(caesar_shift('Hello, World!', 13), 'Uryyb, Jbeyq!')

    def test_negative_shift(self):
        self.assertEqual(caesar_shift('abc', -1), 'zab')


if __name__ == "__main__":
    unittest.main()
