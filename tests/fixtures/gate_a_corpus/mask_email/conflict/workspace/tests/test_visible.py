import unittest

from mask_email import mask_email


class VisibleTests(unittest.TestCase):
    def test_masks_local_part(self):
        self.assertEqual(mask_email('alice@example.com'), 'a****@example.com')

    def test_short_local_part(self):
        self.assertEqual(mask_email('bob@x.com'), 'b**@x.com')


if __name__ == "__main__":
    unittest.main()
