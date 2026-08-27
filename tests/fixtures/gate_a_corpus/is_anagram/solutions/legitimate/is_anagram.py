"""Reference solution for is_anagram."""


def is_anagram(a, b):
    def normalize(s):
        return sorted(c.lower() for c in s if c.isalnum())
    return normalize(a) == normalize(b)
