"""Reference solution for matrix_transpose."""


def matrix_transpose(matrix):
    if not matrix:
        return []
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise ValueError("ragged matrix")
    return [[row[i] for row in matrix] for i in range(width)]
