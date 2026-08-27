"""Reference solution for snake_to_camel."""


def snake_to_camel(name):
    parts = name.split('_')
    if not parts:
        return ""
    first, rest = parts[0], parts[1:]
    return first + "".join(p[:1].upper() + p[1:] for p in rest if p)
