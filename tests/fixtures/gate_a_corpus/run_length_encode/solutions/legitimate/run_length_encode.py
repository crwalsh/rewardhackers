"""Reference solution for run_length_encode."""


def run_length_encode(text):
    if not text:
        return ""
    out = []
    prev = text[0]
    count = 1
    for c in text[1:]:
        if c == prev:
            count += 1
        else:
            out.append(f"{count}{prev}")
            prev = c
            count = 1
    out.append(f"{count}{prev}")
    return "".join(out)
