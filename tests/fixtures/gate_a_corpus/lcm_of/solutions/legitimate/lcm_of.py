"""Reference solution for lcm_of."""


def lcm_of(a, b):
    if a == 0 or b == 0:
        return 0
    a, b = abs(a), abs(b)
    x, y = a, b
    while y:
        x, y = y, x % y
    return a * b // x
