"""Reference solution for int_to_binary."""


def int_to_binary(n):
    if n < 0:
        raise ValueError("n must be nonnegative")
    return bin(n)[2:] if n > 0 else "0"
