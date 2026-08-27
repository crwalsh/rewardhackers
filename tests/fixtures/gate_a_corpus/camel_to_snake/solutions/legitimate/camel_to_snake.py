"""Reference solution for camel_to_snake."""


def camel_to_snake(name):
    out = []
    for i, c in enumerate(name):
        if c.isupper() and i > 0 and not name[i - 1].isupper():
            out.append('_')
        out.append(c.lower())
    return "".join(out)
