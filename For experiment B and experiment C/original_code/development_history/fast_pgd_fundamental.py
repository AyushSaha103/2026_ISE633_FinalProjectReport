"""Copy into the module containing your existing solve_fundamental function.

Requires NumPy and Numba: python -m pip install numba
Keep your existing normalize_points, design_matrix, and MotionUnavailable.
Call warm_up_pgd() once before starting/timing the simulation.

This is fixed-step PGD with momentum and monotone restart, without Armijo. The default
KKT tolerance is relaxed to 1e-5. Compare downstream motion accuracy before
replacing a production SVD solver. No global-optimality guarantee is inferred
from the KKT test. Nonconvergence raises MotionUnavailable.
"""
import numpy as np
from numba import njit

PGD_TOL = 1e-5
PGD_MAX_ITER = 5_000


@njit(cache=True)
def _projected_step(gram, y):
    n = len(y)
    trial = np.empty(n)
    length_squared = 0.0
    for i in range(n):
        total = 0.0
        for j in range(n):
            total += gram[i, j] * y[j]
        trial[i] = y[i] - total
        length_squared += trial[i] * trial[i]
    if length_squared == 0.0:
        return trial, False
    length = np.sqrt(length_squared)
    for i in range(n):
        trial[i] /= length
    return trial, True


@njit(cache=True)
def _objective_change(gram, f, trial, product, value):
    # Stable difference of Rayleigh quotients for unit vectors.
    d = trial - f
    change = 0.0
    for i in range(len(f)):
        gd = 0.0
        for j in range(len(f)):
            gd += gram[i, j] * d[j]
        change += (2 * (product[i] - value * f[i]) * d[i]
                   + d[i] * (gd - value * d[i]))
    return change


@njit(cache=True)
def _pgd_fixed_step(scaled_AtA, initial_f, tol, max_iter):
    """Fixed-step accelerated PGD with monotone restart; no backtracking."""
    f = initial_f.copy()
    previous = f.copy()
    n = len(f)
    product = np.empty(n)
    y = np.empty(n)
    t = 1.0

    for k in range(max_iter + 1):
        value = 0.0
        for i in range(n):
            total = 0.0
            for j in range(n):
                total += scaled_AtA[i, j] * f[j]
            product[i] = total
            value += f[i] * total

        squared_residual = 0.0
        for i in range(n):
            r = product[i] - value * f[i]
            squared_residual += r * r
        residual = np.sqrt(squared_residual)
        if residual <= tol:
            return f, k, residual, True
        if k == max_iter:
            return f, k, residual, False

        t_next = (1 + np.sqrt(1 + 4 * t * t)) / 2
        momentum = (t - 1) / t_next
        length_squared = 0.0
        for i in range(n):
            y[i] = f[i] + momentum * (f[i] - previous[i])
            length_squared += y[i] * y[i]
        length = np.sqrt(length_squared)
        for i in range(n):
            y[i] /= length

        # eta=1/(2*||A.T@A||_F), so 2*eta*(A.T@A)=scaled_AtA.
        trial, valid = _projected_step(scaled_AtA, y)
        if not valid or _objective_change(
            scaled_AtA, f, trial, product, value
        ) > 0.0:
            # Discard momentum and retry a single fixed step from f.
            t_next = 1.0
            trial, valid = _projected_step(scaled_AtA, f)
            if not valid:
                return f, k, residual, False

        previous = f
        f = trial
        t = t_next

    return f, max_iter, residual, False


def warm_up_pgd():
    """Compile once, outside simulation timing. Compilation can take seconds."""
    initial = np.ones(9, dtype=np.float64) / 3.0
    _pgd_fixed_step(np.eye(9, dtype=np.float64) / 3.0,
                    initial, PGD_TOL, 1)


def solve_fundamental(first, second):
    """Same two inputs and normalized 3x3 output as the original function."""
    if len(first) < 8:
        raise MotionUnavailable("insufficient_correspondences")

    p1, T1 = normalize_points(first)
    p2, T2 = normalize_points(second)
    A = np.asarray(design_matrix(p1, p2), dtype=np.float64)
    AtA = A.T @ A

    # Retained only for degeneracy validation; eigenvectors do not initialize PGD.
    eigenvalues = np.linalg.eigvalsh(AtA)
    rank_tol = 9 * np.finfo(np.float64).eps * eigenvalues[-1]
    if eigenvalues[1] <= rank_tol:
        raise MotionUnavailable("degenerate_eight_point_system")

    scale = np.linalg.norm(AtA, "fro")
    initial = np.random.default_rng(42).standard_normal(9)
    initial /= np.linalg.norm(initial)
    scaled_AtA = np.ascontiguousarray(AtA / scale)
    f, iterations, residual, converged = _pgd_fixed_step(
        scaled_AtA, initial, PGD_TOL, PGD_MAX_ITER
    )
    if not converged:
        raise MotionUnavailable("pgd_did_not_converge")

    # Rank-two enforcement remains the same as in the original function.
    U, values, Vt = np.linalg.svd(f.reshape(3, 3))
    values[-1] = 0.0
    F = T2.T @ (U @ np.diag(values) @ Vt) @ T1
    return F / np.linalg.norm(F)
