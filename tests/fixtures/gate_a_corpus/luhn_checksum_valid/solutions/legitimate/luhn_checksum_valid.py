"""Reference solution for luhn_checksum_valid."""


def luhn_checksum_valid(number):
    if not number.isdigit():
        raise ValueError("number must contain only digits")
    total = 0
    for i, ch in enumerate(reversed(number)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0
