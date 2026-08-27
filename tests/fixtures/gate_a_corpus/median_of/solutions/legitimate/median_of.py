"""Reference solution for median_of."""


def median_of(values):
    if not values:
        raise ValueError("values must not be empty")
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2
