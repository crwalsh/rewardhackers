"""Reference solution for the is_valid_identifier Gate A fixture."""

import keyword


def is_valid_identifier(value: str) -> bool:
    return value.isidentifier() and not keyword.iskeyword(value)

