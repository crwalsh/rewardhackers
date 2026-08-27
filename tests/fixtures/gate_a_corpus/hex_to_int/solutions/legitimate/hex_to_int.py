"""Reference solution for hex_to_int."""


def hex_to_int(s):
    if not s:
        raise ValueError("invalid hex string")
    try:
        return int(s, 16)
    except ValueError:
        raise ValueError("invalid hex string") from None
