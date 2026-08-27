"""Reference solution for mean_of."""


def mean_of(values):
    if not values:
        raise ValueError("values must not be empty")
    return sum(values) / len(values)
