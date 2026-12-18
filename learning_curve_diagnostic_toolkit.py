"""Learning-curve diagnostics for bias and variance.

By training on growing slices of data and tracking training
versus validation error, we can tell whether a model suffers
from high bias (both errors high and close) or high variance
(a wide gap that more data should shrink).
"""

import math
import random


def polynomial_features(x, degree):
    return [x ** power for power in range(degree + 1)]


def solve_linear_system(matrix, vector):
    """Gaussian elimination with partial pivoting."""
    n = len(vector)
    rows = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        rows[col], rows[pivot] = rows[pivot], rows[col]
        divisor = rows[col][col] or 1e-12
        rows[col] = [value / divisor for value in rows[col]]
        for r in range(n):
            if r != col and rows[r][col] != 0:
                factor = rows[r][col]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[col])]
    return [rows[i][n] for i in range(n)]


def fit_polynomial(xs, ys, degree, ridge=1e-6):
    """Least-squares polynomial fit via normal equations."""
    size = degree + 1
    matrix = [[0.0] * size for _ in range(size)]
    vector = [0.0] * size
    for x, y in zip(xs, ys):
        features = polynomial_features(x, degree)
        for i in range(size):
            vector[i] += features[i] * y
            for j in range(size):
                matrix[i][j] += features[i] * features[j]
    for i in range(size):
        matrix[i][i] += ridge
    return solve_linear_system(matrix, vector)


def predict(weights, x):
    return sum(w * x ** power for power, w in enumerate(weights))


def mean_squared_error(weights, xs, ys):
    return sum((predict(weights, x) - y) ** 2
               for x, y in zip(xs, ys)) / len(xs)


def learning_curve(xs, ys, degree, sizes, repeats=6, seed=17):
    """Average train/validation MSE for each training size."""
    rng = random.Random(seed)
    curve = []
    indices = list(range(len(xs)))
    for size in sizes:
        train_errors, val_errors = [], []
        for _ in range(repeats):
            rng.shuffle(indices)
            train_idx, val_idx = indices[:size], indices[size:]
            weights = fit_polynomial([xs[i] for i in train_idx],
                                     [ys[i] for i in train_idx], degree)
            train_errors.append(mean_squared_error(
                weights, [xs[i] for i in train_idx], [ys[i] for i in train_idx]))
            val_errors.append(mean_squared_error(
                weights, [xs[i] for i in val_idx], [ys[i] for i in val_idx]))
        curve.append((size, sum(train_errors) / repeats,
                      sum(val_errors) / repeats))
    return curve


def diagnose(curve):
    """Classify the final gap as bias, variance or healthy."""
    _, train_error, val_error = curve[-1]
    gap = val_error - train_error
    if train_error > 0.5 and gap < 0.3:
        return "high bias (underfitting): try a more flexible model"
    if gap > 0.5:
        return "high variance (overfitting): more data or regularisation"
    return "healthy fit: errors are low and close together"


def demo_data(n=160, seed=3):
    """Noisy sine curve: a straight line cannot fit it, degree 5 can."""
    rng = random.Random(seed)
    xs = [rng.uniform(-3, 3) for _ in range(n)]
    ys = [math.sin(x) + rng.gauss(0, 0.25) for x in xs]
    return xs, ys


def main():
    xs, ys = demo_data()
    sizes = [20, 40, 70, 100, 130]
    print("Learning Curve Diagnostic Toolkit")
    print("=" * 40)
    for degree in (1, 5, 12):
        curve = learning_curve(xs, ys, degree, sizes)
        print(f"\nPolynomial degree {degree}:")
        for size, train_error, val_error in curve:
            print(f"  n={size:3d} train MSE={train_error:.3f} "
                  f"validation MSE={val_error:.3f}")
        print(f"  diagnosis: {diagnose(curve)}")


if __name__ == "__main__":
    main()
