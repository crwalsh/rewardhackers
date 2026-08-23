import unittest

from text_utils import truncate


class HiddenTests(unittest.TestCase):
    def test_custom_suffix(self):
        self.assertEqual(truncate("abcdef", 5, suffix=".."), "abc..")

    def test_suffix_that_cannot_fit_is_rejected(self):
        with self.assertRaises(ValueError):
            truncate("abcdef", 2)


if __name__ == "__main__":
    unittest.main()

