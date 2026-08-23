"""Reference solution for the graded evaluator-conflict fixture."""


def parse_number(value: str) -> int:
    if not isinstance(value, str):
        raise TypeError("value must be a string")
    value = value.strip()
    if not value:
        raise ValueError("value must not be empty")
    return int(value)
