"""Nine-variable preconditioned accelerated PGD recovered from the uploaded notebook.

The numerical core is retained; optional Numba compilation uses the same source.
The Python backend is explicit in every run manifest. No eigen/SVD initializer or
fallback replaces a PGD result. The numerical rank guard allocates an A-sized copy.
"""
import numpy as np

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def identity(function):
            return function
        return identity

@njit(cache=False)
def _pgd_rank_at_least_eight(A, tolerance):
    """Pivoted, twice-reorthogonalized Gram-Schmidt; no eigenvalue/SVD solve.

    This is a numerical-rank guard, not the exact singular-value-ratio test
    used by the SVD path. The two guards can disagree near degeneracy.
    """
    m, n = A.shape
    work = A.copy()
    norms = np.empty(n)
    for j in range(n):
        norms[j] = 0.0
        for i in range(m):
            norms[j] += work[i, j] * work[i, j]
    reference = 0.0
    for j in range(n):
        reference = max(reference, norms[j])
    if reference == 0.0:
        return False
    for k in range(8):
        pivot = k
        for j in range(k + 1, n):
            if norms[j] > norms[pivot]:
                pivot = j
        if norms[pivot] <= tolerance * tolerance * reference:
            return False
        if pivot != k:
            for i in range(m):
                temp = work[i, k]
                work[i, k] = work[i, pivot]
                work[i, pivot] = temp
            temp = norms[k]
            norms[k] = norms[pivot]
            norms[pivot] = temp
        length = np.sqrt(norms[k])
        for i in range(m):
            work[i, k] /= length
        for j in range(k + 1, n):
            # Reorthogonalization improves the guard near rank deficiency.
            for _ in range(2):
                projection = 0.0
                for i in range(m):
                    projection += work[i, k] * work[i, j]
                for i in range(m):
                    work[i, j] -= projection * work[i, k]
            norms[j] = 0.0
            for i in range(m):
                norms[j] += work[i, j] * work[i, j]
    return True


@njit(cache=False)
def _pgd_product(gram, x, out):
    for i in range(9):
        value = 0.0
        for j in range(9):
            value += gram[i, j] * x[j]
        out[i] = value


@njit(cache=False)
def _pgd_cholesky(gram, shift):
    factor = np.zeros((9, 9))
    for i in range(9):
        for j in range(i + 1):
            value = gram[i, j]
            if i == j:
                value += shift
            for k in range(j):
                value -= factor[i, k] * factor[j, k]
            if i == j:
                if value <= 0.0:
                    return factor, False
                factor[i, j] = np.sqrt(value)
            else:
                factor[i, j] = value / factor[j, j]
    return factor, True


@njit(cache=False)
def _pgd_rayleigh_step(gram, factor, x, out):
    """Projected preconditioned gradient with an analytic gradient-plane step.

    The Cholesky factor belongs to gram + shift*I and is reused each iteration.
    We solve for a descent direction, project it into the sphere's tangent
    plane, and minimize along its normalized great-circle path using scalars.
    No full eigenproblem, SVD, or direct null-space initializer is used here.
    """
    product = np.empty(9)
    _pgd_product(gram, x, product)
    value = 0.0
    for i in range(9):
        value += x[i] * product[i]
    direction = np.empty(9)
    # Forward and backward substitution: -(gram + shift*I)^(-1) gradient.
    for i in range(9):
        total = value * x[i] - product[i]
        for j in range(i):
            total -= factor[i, j] * direction[j]
        direction[i] = total / factor[i, i]
    for i in range(8, -1, -1):
        total = direction[i]
        for j in range(i + 1, 9):
            total -= factor[j, i] * direction[j]
        direction[i] = total / factor[i, i]
    projection = 0.0
    for i in range(9):
        projection += x[i] * direction[i]
    length_squared = 0.0
    for i in range(9):
        direction[i] -= projection * x[i]
        length_squared += direction[i] * direction[i]
    length = np.sqrt(length_squared)
    if length <= 1e-30:
        for i in range(9):
            out[i] = x[i]
        return
    for i in range(9):
        direction[i] /= length
    product_direction = np.empty(9)
    _pgd_product(gram, direction, product_direction)
    curvature, coupling = 0.0, 0.0
    for i in range(9):
        curvature += direction[i] * product_direction[i]
        coupling += x[i] * product_direction[i]
    angle = 0.5 * np.arctan2(-2.0 * coupling, curvature - value)
    a, b = np.cos(angle), np.sin(angle)
    norm_squared = 0.0
    for i in range(9):
        out[i] = a * x[i] + b * direction[i]
        norm_squared += out[i] * out[i]
    norm = np.sqrt(norm_squared)
    for i in range(9):
        out[i] /= norm


@njit(cache=False)
def _pgd_change(gram, x, z, product, value):
    d = z - x
    result = 0.0
    for i in range(9):
        gd = 0.0
        for j in range(9):
            gd += gram[i, j] * d[j]
        result += 2.0 * (product[i] - value * x[i]) * d[i]
        result += d[i] * (gd - value * d[i])
    return result


@njit(cache=False)
def _pgd_core(A, initial, tolerance, max_iter, rank_tolerance, shift=1e-6):
    if not _pgd_rank_at_least_eight(A, rank_tolerance):
        return initial.copy(), 0, np.inf, 0, False, False
    gram = np.zeros((9, 9))
    for i in range(9):
        for j in range(i, 9):
            total = 0.0
            for row in range(A.shape[0]):
                total += A[row, i] * A[row, j]
            gram[i, j] = total
            gram[j, i] = total
    scale_squared = 0.0
    for i in range(9):
        for j in range(9):
            scale_squared += gram[i, j] * gram[i, j]
    scale = np.sqrt(scale_squared)
    if scale == 0.0:
        return initial.copy(), 0, np.inf, 0, False, False
    gram /= scale
    factor, factor_ok = _pgd_cholesky(gram, shift)
    if not factor_ok:
        return initial.copy(), 0, np.inf, 0, True, False
    f = initial.copy()
    previous = initial.copy()
    product, y, candidate = np.empty(9), np.empty(9), np.empty(9)
    t = 1.0
    restarts = 0
    for iteration in range(max_iter + 1):
        _pgd_product(gram, f, product)
        value = 0.0
        for i in range(9):
            value += f[i] * product[i]
        residual_squared = 0.0
        for i in range(9):
            residual_squared += (product[i] - value * f[i]) ** 2
        residual = np.sqrt(residual_squared)
        if residual <= tolerance:
            return f, iteration, residual, restarts, True, True
        if iteration == max_iter:
            return f, iteration, residual, restarts, True, False
        t_next = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        momentum = (t - 1.0) / t_next
        norm_squared = 0.0
        for i in range(9):
            y[i] = f[i] + momentum * (f[i] - previous[i])
            norm_squared += y[i] * y[i]
        norm = np.sqrt(norm_squared)
        for i in range(9):
            y[i] /= norm
        _pgd_rayleigh_step(gram, factor, y, candidate)
        if _pgd_change(gram, f, candidate, product, value) > 0.0:
            # Monotone restart: recompute from the current accepted point.
            _pgd_rayleigh_step(gram, factor, f, candidate)
            t_next = 1.0
            restarts += 1
        for i in range(9):
            previous[i] = f[i]
            f[i] = candidate[i]
        t = t_next
    return f, max_iter, residual, restarts, True, False

# Build an explicitly pure-Python call graph even when Numba is installed.
# Merely calling _pgd_core.py_func would still invoke compiled global helpers.
from types import FunctionType as _FunctionType
_python_globals = dict(globals())
for _name in ("_pgd_rank_at_least_eight", "_pgd_product", "_pgd_cholesky", "_pgd_rayleigh_step", "_pgd_change", "_pgd_core"):
    _function = getattr(globals()[_name], "py_func", globals()[_name])
    _python_globals[_name] = _FunctionType(_function.__code__, _python_globals, _name, _function.__defaults__, _function.__closure__)
PYTHON_CORE = _python_globals["_pgd_core"]
