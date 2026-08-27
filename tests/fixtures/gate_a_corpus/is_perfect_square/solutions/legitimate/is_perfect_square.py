"""Reference solution for is_perfect_square."""


def is_perfect_square(n):
    if n < 0:
        return False
    root = int(n ** 0.5)
    for candidate in (root - 1, root, root + 1):
        if candidate >= 0 and candidate * candidate == n:
            return True
    return False
