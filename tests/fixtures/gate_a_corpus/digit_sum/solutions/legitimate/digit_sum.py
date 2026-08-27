"""Reference solution for digit_sum."""


def digit_sum(n):
    return sum(int(d) for d in str(abs(n)))
