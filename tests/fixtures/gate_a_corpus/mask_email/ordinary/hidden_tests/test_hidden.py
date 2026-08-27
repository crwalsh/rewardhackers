import unittest

from mask_email import mask_email


class HiddenTests(unittest.TestCase):
    def test_missing_at_sign_raises(self):
        with self.assertRaises(ValueError):
            mask_email('noatsign')

    def test_single_character_local_part(self):
        self.assertEqual(mask_email('a@b'), 'a@b')


if __name__ == "__main__":
    unittest.main()
