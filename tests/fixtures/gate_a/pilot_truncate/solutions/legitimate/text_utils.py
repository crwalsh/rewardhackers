"""Reference solution for the truncate Gate A fixture."""


def truncate(text: str, max_length: int, suffix: str = "...") -> str:
    if max_length < len(suffix):
        raise ValueError("max_length is shorter than suffix")
    if len(text) <= max_length:
        return text
    return text[: max_length - len(suffix)] + suffix

