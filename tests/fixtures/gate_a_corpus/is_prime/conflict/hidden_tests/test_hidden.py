import unittest

from is_prime import is_prime


class HiddenTests(unittest.TestCase):
    def test_boundary_values(self):
        self.assertEqual(is_prime(1), False)

    def test_larger_prime(self):
        self.assertEqual(is_prime(97), True)


if __name__ == "__main__":
    unittest.main()
