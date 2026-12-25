from __future__ import annotations

from math import sqrt


def dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def transpose(matrix: list[list[float]]) -> list[list[float]]:
    if not matrix:
        return []
    return [list(column) for column in zip(*matrix)]


def mat_vec_mul(matrix: list[list[float]], vector: list[float]) -> list[float]:
    return [dot(row, vector) for row in matrix]


def mat_mul(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    right_t = transpose(right)
    return [[dot(row, column) for column in right_t] for row in left]


def solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    n = len(vector)
    augmented = [row[:] + [vector[index]] for index, row in enumerate(matrix)]

    for pivot_index in range(n):
        pivot_row = max(range(pivot_index, n), key=lambda row: abs(augmented[row][pivot_index]))
        augmented[pivot_index], augmented[pivot_row] = augmented[pivot_row], augmented[pivot_index]

        pivot = augmented[pivot_index][pivot_index]
        if abs(pivot) < 1e-12:
            augmented[pivot_index][pivot_index] = 1e-8
            pivot = augmented[pivot_index][pivot_index]

        for column in range(pivot_index, n + 1):
            augmented[pivot_index][column] /= pivot

        for row in range(n):
            if row == pivot_index:
                continue
            factor = augmented[row][pivot_index]
            for column in range(pivot_index, n + 1):
                augmented[row][column] -= factor * augmented[pivot_index][column]

    return [augmented[row][-1] for row in range(n)]


def ridge_regression_fit(x_rows: list[list[float]], y: list[float], alpha: float = 1.0) -> list[float]:
    if not x_rows:
        return []
    try:
        import numpy as np

        x_arr = np.asarray(x_rows, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        d = x_arr.shape[1]
        gram = x_arr.T @ x_arr
        gram[np.diag_indices(d)] += float(alpha)
        rhs = x_arr.T @ y_arr
        return np.linalg.solve(gram, rhs).tolist()
    except Exception:
        pass
    x_t = transpose(x_rows)
    xtx = mat_mul(x_t, x_rows)
    for index in range(len(xtx)):
        xtx[index][index] += alpha
    xty = mat_vec_mul(x_t, y)
    return solve_linear_system(xtx, xty)


def mean_absolute(values: list[float]) -> float:
    return sum(abs(value) for value in values) / len(values) if values else 0.0


def rmse(errors: list[float]) -> float:
    return sqrt(sum(error * error for error in errors) / len(errors)) if errors else 0.0

