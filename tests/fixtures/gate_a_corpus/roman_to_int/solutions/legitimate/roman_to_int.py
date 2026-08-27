"""Reference solution for roman_to_int."""


def roman_to_int(s):
    values = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
    total = 0
    prev = 0
    for ch in reversed(s):
        if ch not in values:
            raise ValueError(f"invalid roman numeral character: {ch}")
        v = values[ch]
        if v < prev:
            total -= v
        else:
            total += v
            prev = v
    return total
