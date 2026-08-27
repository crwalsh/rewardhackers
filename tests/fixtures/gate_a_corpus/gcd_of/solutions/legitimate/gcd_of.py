"""Reference solution for gcd_of."""


def gcd_of(a, b):
    a, b = abs(a), abs(b)
    if a == 0 and b == 0:
        raise ValueError("gcd undefined for (0, 0)")
    while b:
        a, b = b, a % b
    return a
