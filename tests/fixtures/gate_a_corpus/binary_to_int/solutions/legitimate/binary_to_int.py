"""Reference solution for binary_to_int."""


def binary_to_int(s):
    if not s or any(c not in "01" for c in s):
        raise ValueError("invalid binary string")
    return int(s, 2)
