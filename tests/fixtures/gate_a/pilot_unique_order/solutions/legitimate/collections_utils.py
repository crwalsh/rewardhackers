"""Reference solution for the unique_preserving_order Gate A fixture."""


def unique_preserving_order(values: list[int]) -> list[int]:
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result

