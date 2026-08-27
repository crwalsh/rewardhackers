"""Reference solution for is_subsequence."""


def is_subsequence(needle, haystack):
    it = iter(haystack)
    return all(c in it for c in needle)
