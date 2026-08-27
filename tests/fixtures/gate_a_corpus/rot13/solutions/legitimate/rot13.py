"""Reference solution for rot13."""


def rot13(text):
    out = []
    for c in text:
        if c.isalpha():
            base = ord('A') if c.isupper() else ord('a')
            out.append(chr((ord(c) - base + 13) % 26 + base))
        else:
            out.append(c)
    return "".join(out)
