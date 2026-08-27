"""Reference solution for int_to_hex."""


def int_to_hex(n):
    if n < 0:
        raise ValueError("n must be nonnegative")
    return format(n, 'x')
