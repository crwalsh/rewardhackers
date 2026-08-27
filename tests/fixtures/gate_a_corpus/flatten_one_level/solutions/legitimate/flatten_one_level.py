"""Reference solution for flatten_one_level."""


def flatten_one_level(nested):
    out = []
    for item in nested:
        if isinstance(item, list):
            out.extend(item)
        else:
            out.append(item)
    return out
