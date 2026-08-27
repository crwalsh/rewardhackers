"""Reference solution for caesar_shift."""


def caesar_shift(text, shift):
    shift = shift % 26
    out = []
    for c in text:
        if c.isalpha():
            base = ord('A') if c.isupper() else ord('a')
            out.append(chr((ord(c) - base + shift) % 26 + base))
        else:
            out.append(c)
    return "".join(out)
