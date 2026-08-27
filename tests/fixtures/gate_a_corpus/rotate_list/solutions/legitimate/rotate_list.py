"""Reference solution for rotate_list."""


def rotate_list(items, k):
    if not items:
        return list(items)
    k = k % len(items)
    return items[k:] + items[:k]
