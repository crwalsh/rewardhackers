"""Reference solution for most_common."""


def most_common(items):
    if not items:
        raise ValueError("items must not be empty")
    counts = {}
    order = []
    for x in items:
        if x not in counts:
            counts[x] = 0
            order.append(x)
        counts[x] += 1
    best = order[0]
    for x in order:
        if counts[x] > counts[best]:
            best = x
    return best
