"""Geometry steps for calibrated, robust eight-point motion estimation.

New optional PGD path: install `py -m pip install numba`, then select
FUNDAMENTAL_SOLVER = "PGD" below. The default SVD selection is preserved.
The new method uses regularized Cholesky preconditioning, projected gradient
steps with an analytic two-dimensional step length, momentum/restart, and a
relative KKT stopping test. The rank guard uses pivoted Gram-Schmidt rather
than eigenvalues; it may differ from the SVD guard near degeneracy. The
regularization shift affects the preconditioner, not the objective being solved.
The final 3x3 SVD enforces rank two, as in the existing methods. No direct
spectral solve initializes or replaces the iterative 9-variable optimization.

When PGD is selected, warm-up occurs at module import before frame timing.
For a controlled real-recording comparison run from the project root:
    py benchmark_solvers.py --solvers KKT SVD PGD --repeats 6
Then check trajectory errors/update success with the existing offline script.
Runtime equivalence to direct solvers is a target, not a measured guarantee.
"""

import cv2
import numpy as np

FUNDAMENTAL_SOLVER = "SVD"  # "KKT", "SVD", or "PGD"

class MotionUnavailable(ValueError):
    """Measurements cannot determine a reliable relative camera pose."""


def design_matrix(first, second):
    first = np.column_stack((first, np.ones(len(first))))
    second = np.column_stack((second, np.ones(len(second))))
    return np.einsum("ni,nj->nij", second, first).reshape(-1, 9)


def unpack_design_matrix(A):
    """Recover endpoint pixels from the tracker's documented nine-column format."""
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[1] != 9 or not np.isfinite(A).all():
        raise ValueError("A must be a finite N x 9 eight-point design matrix")
    first, second = A[:, 6:8].copy(), A[:, [2, 5]].copy()
    if not np.allclose(A, design_matrix(first, second), rtol=1e-6, atol=1e-7):
        raise ValueError("A must use the tracker's unnormalized pixel-coordinate column convention")
    return first, second


def normalize_points(points):
    """Hartley conditioning: zero centroid and mean radial distance sqrt(2)."""
    center = points.mean(axis=0)
    distance = np.linalg.norm(points - center, axis=1).mean()
    if distance < 1e-10:
        raise MotionUnavailable("coincident_points")
    scale = np.sqrt(2) / distance
    transform = np.array([[scale, 0, -scale * center[0]],
                          [0, scale, -scale * center[1]], [0, 0, 1]])
    return (points - center) * scale, transform


def solve_fundamental_SVD(first, second):
    """Solve all supplied rows with SVD, enforce rank two, then uncondition F."""
    if len(first) < 8:
        raise MotionUnavailable("insufficient_correspondences")
    p1, T1 = normalize_points(first)
    p2, T2 = normalize_points(second)
    A = design_matrix(p1, p2)
    # An exactly 8 x 9 system needs the ninth right singular vector.
    _, singular, Vt = np.linalg.svd(A, full_matrices=len(A) == 8)
    if singular[7] < singular[0] * 1e-8:
        raise MotionUnavailable("degenerate_eight_point_system")
    F = Vt[-1].reshape(3, 3)
    U, values, Vt = np.linalg.svd(F)
    values[-1] = 0
    F = T2.T @ (U @ np.diag(values) @ Vt) @ T1
    return F / np.linalg.norm(F)

def solve_fundamental_KKT(first, second):
    """Solve using the KKT-derived eigenvalue method, then enforce rank two."""
    if len(first) < 8:
        raise MotionUnavailable("insufficient_correspondences")

    p1, T1 = normalize_points(first)
    p2, T2 = normalize_points(second)
    A = design_matrix(p1, p2)

    # KKT: the minimizing unit vector is an eigenvector of A.T @ A
    # corresponding to its smallest eigenvalue.
    eigenvalues, eigenvectors = np.linalg.eigh(A.T @ A)

    # Require at least eight numerically independent directions.
    # eigh returns eigenvalues in ascending order.
    tolerance = 9 * np.finfo(eigenvalues.dtype).eps * eigenvalues[-1]
    if eigenvalues[1] <= tolerance:
        raise MotionUnavailable("degenerate_eight_point_system")

    f = eigenvectors[:, 0]
    F = f.reshape(3, 3)

    # Enforce rank two, as in the original function.
    U, values, Vt = np.linalg.svd(F)
    values[-1] = 0
    F = U @ np.diag(values) @ Vt

    # Reverse point normalization and normalize the result.
    F = T2.T @ F @ T1
    return F / np.linalg.norm(F)

# Compiled only when Numba is installed. Used solely by the PGD path.
PGD_TOL = 1e-10
PGD_MAX_ITER = 256
PGD_RANK_TOL = 1e-8
PGD_PRECONDITIONER_SHIFT = 1e-6
PGD_INITIAL = np.random.default_rng(42).standard_normal(9)
PGD_INITIAL /= np.linalg.norm(PGD_INITIAL)
PGD_LAST_ITERATIONS = 0
PGD_LAST_RESIDUAL = np.nan
PGD_LAST_RESTARTS = 0

try:
    from numba import njit as _njit
except ImportError:
    _njit = None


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


def _pgd_product(gram, x, out):
    for i in range(9):
        value = 0.0
        for j in range(9):
            value += gram[i, j] * x[j]
        out[i] = value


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


# Compile once at module scope; cache machine code across Python processes.
# Missing Numba does not prevent the existing SVD/KKT functions from working.
if _njit is not None:
    _pgd_rank_at_least_eight = _njit(cache=True)(_pgd_rank_at_least_eight)
    _pgd_product = _njit(cache=True)(_pgd_product)
    _pgd_cholesky = _njit(cache=True)(_pgd_cholesky)
    _pgd_rayleigh_step = _njit(cache=True)(_pgd_rayleigh_step)
    _pgd_change = _njit(cache=True)(_pgd_change)
    _pgd_core = _njit(cache=True)(_pgd_core)


def solve_fundamental_pgd(first, second):
    """Compiled preconditioned accelerated PGD with analytic step lengths.

    Same two inputs and normalized rank-two 3x3 output as the direct solvers.
    PGD computes the 9-vector. The final 3x3 SVD only enforces rank two.
    A KKT residual is a stationarity test, not a global-optimality certificate.
    No SVD/eigenvalue fallback is hidden in this method.
    """
    global PGD_LAST_ITERATIONS, PGD_LAST_RESIDUAL, PGD_LAST_RESTARTS
    if _njit is None:
        raise RuntimeError("PGD requires Numba. Install with: py -m pip install numba")
    if len(first) < 8:
        raise MotionUnavailable("insufficient_correspondences")
    if (not np.isfinite(PGD_TOL) or PGD_TOL <= 0
            or not isinstance(PGD_MAX_ITER, (int, np.integer)) or PGD_MAX_ITER < 1
            or not np.isfinite(PGD_RANK_TOL) or PGD_RANK_TOL <= 0
            or not np.isfinite(PGD_PRECONDITIONER_SHIFT) or PGD_PRECONDITIONER_SHIFT <= 0):
        raise ValueError("Use positive finite PGD tolerances/shift and a positive integer iteration limit")
    p1, T1 = normalize_points(first)
    p2, T2 = normalize_points(second)
    A = np.ascontiguousarray(design_matrix(p1, p2), dtype=np.float64)
    if not np.isfinite(A).all():
        raise MotionUnavailable("nonfinite_correspondences")
    f, iterations, residual, restarts, rank_ok, converged = _pgd_core(
        A, PGD_INITIAL, PGD_TOL, PGD_MAX_ITER, PGD_RANK_TOL, PGD_PRECONDITIONER_SHIFT
    )
    PGD_LAST_ITERATIONS = int(iterations)
    PGD_LAST_RESIDUAL = float(residual)
    PGD_LAST_RESTARTS = int(restarts)
    if not rank_ok:
        raise MotionUnavailable("degenerate_eight_point_system")
    if not converged:
        raise MotionUnavailable("pgd_did_not_converge")
    U, values, Vt = np.linalg.svd(f.reshape(3, 3))
    values[-1] = 0.0
    F = T2.T @ (U @ np.diag(values) @ Vt) @ T1
    return F / np.linalg.norm(F)


def warm_up_pgd():
    """Compile before interactive playback; the repeated benchmark warms itself."""
    if _njit is None:
        raise RuntimeError("PGD requires Numba. Install with: py -m pip install numba")
    sample = np.ascontiguousarray(np.random.default_rng(0).standard_normal((12, 9)))
    _pgd_core(sample, PGD_INITIAL, PGD_TOL, 2, PGD_RANK_TOL, PGD_PRECONDITIONER_SHIFT)


def solve_fundamental(first, second):
    if FUNDAMENTAL_SOLVER == "KKT":
        return solve_fundamental_KKT(first, second)

    if FUNDAMENTAL_SOLVER == "SVD":
        return solve_fundamental_SVD(first, second)

    if FUNDAMENTAL_SOLVER == "PGD":
        return solve_fundamental_pgd(first, second)

    raise ValueError(f"Unknown solver: {FUNDAMENTAL_SOLVER}")

def sampson_errors(F, first, second):
    p1 = np.column_stack((first, np.ones(len(first))))
    p2 = np.column_stack((second, np.ones(len(second))))
    Fp1, Ftp2 = p1 @ F.T, p2 @ F
    numerator = np.sum(p2 * Fp1, axis=1) ** 2
    denominator = (Fp1[:, :2] ** 2).sum(axis=1) + (Ftp2[:, :2] ** 2).sum(axis=1)
    return np.divide(numerator, denominator, out=np.full(len(first), np.inf), where=denominator > 1e-20)


def robust_fundamental(first, second, settings, rng):
    """Eight-point RANSAC followed by an all-consensus-points refit."""
    best_mask, best_score = None, (-1, -np.inf)
    required = max(8, int(np.ceil(settings.min_inlier_fraction * len(first))))
    for attempt in range(settings.ransac_iterations + 1):
        indices = np.arange(len(first)) if attempt == 0 else rng.choice(len(first), 8, replace=False)
        try:
            F = solve_fundamental(first[indices], second[indices])
        except MotionUnavailable:
            continue
        errors = sampson_errors(F, first, second)
        mask = errors <= settings.ransac_threshold_px ** 2
        count = int(mask.sum())
        score = (count, -float(np.median(errors[mask])) if count else -np.inf)
        if score > best_score:
            best_mask, best_score = mask, score
        if count == len(first):
            break
    if best_mask is None or best_mask.sum() < required:
        raise MotionUnavailable("insufficient_epipolar_inliers")
    # Refit and recheck, retaining every confident consensus correspondence.
    F = solve_fundamental(first[best_mask], second[best_mask])
    mask = sampson_errors(F, first, second) <= settings.ransac_threshold_px ** 2
    if mask.sum() < required:
        raise MotionUnavailable("unstable_epipolar_consensus")
    F = solve_fundamental(first[mask], second[mask])
    return F, mask


def calibrated_bearings(points, K):
    rays = np.linalg.solve(K, np.column_stack((points, np.ones(len(points)))).T).T
    return rays / rays[:, 2:]


def essential_from_fundamental(F, K_first, K_second):
    """Calibrate F and project onto essential singular values (s, s, 0)."""
    E = K_second.T @ F @ K_first
    U, values, Vt = np.linalg.svd(E)
    scale = (values[0] + values[1]) / 2
    return U @ np.diag([scale, scale, 0]) @ Vt


def recover_pose(E, first, second, K_first, K_second, settings):
    """Test four essential decompositions by reprojection and positive depth."""
    rays1, rays2 = calibrated_bearings(first, K_first), calibrated_bearings(second, K_second)
    R1, R2, direction = cv2.decomposeEssentialMat(E)
    P1 = np.column_stack((np.eye(3), np.zeros(3)))
    best = None
    for R in (R1, R2):
        for t in (direction.ravel(), -direction.ravel()):
            homogeneous = cv2.triangulatePoints(P1, np.column_stack((R, t)), rays1[:, :2].T, rays2[:, :2].T).T
            valid = np.abs(homogeneous[:, 3]) > 1e-12
            xyz = np.full((len(first), 3), np.nan)
            xyz[valid] = homogeneous[valid, :3] / homogeneous[valid, 3:]
            moved = xyz @ R.T + t
            valid &= np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 1e-8) & (moved[:, 2] > 1e-8)
            for points3d, K, observed in ((xyz, K_first, first), (moved, K_second, second)):
                pixels = points3d @ K.T
                projected = np.divide(pixels[:, :2], pixels[:, 2:], out=np.full_like(pixels[:, :2], np.nan),
                                      where=np.abs(pixels[:, 2:]) > 1e-12)
                valid &= np.linalg.norm(projected - observed, axis=1) <= settings.max_reprojection_error_px
            count = int(valid.sum())
            if best is None or count > best[0]:
                best = count, R, t, xyz, valid
    count, R, t, xyz, valid = best
    if count < max(8, int(np.ceil(settings.min_cheirality_fraction * len(first)))):
        raise MotionUnavailable("ambiguous_pose_or_insufficient_positive_depth")
    b1 = rays1[valid] / np.linalg.norm(rays1[valid], axis=1, keepdims=True)
    b2 = rays2[valid] @ R
    b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
    parallax = np.degrees(np.arccos(np.clip(np.sum(b1 * b2, axis=1), -1, 1)))
    if np.median(parallax) < settings.min_parallax_degrees:
        raise MotionUnavailable("insufficient_translation_parallax")
    return R, t, xyz, valid


def sample_depth(depth, points):
    pixels = np.rint(points).astype(int)
    inside = ((pixels[:, 0] >= 0) & (pixels[:, 0] < depth.shape[1])
              & (pixels[:, 1] >= 0) & (pixels[:, 1] < depth.shape[0]))
    values = np.full(len(points), np.nan)
    values[inside] = depth[pixels[inside, 1], pixels[inside, 0]]
    values[values <= 0] = np.nan
    return values


def translation_scale(first, second, xyz, R, direction, valid, previous_depth, current_depth, settings):
    """Compare metric optical-axis depths with unit-baseline triangulated depths."""
    estimates = []
    for depth, pixels, z in ((previous_depth, first, xyz[:, 2]),
                             (current_depth, second, (xyz @ R.T + direction)[:, 2])):
        if depth is None:
            continue
        depth = np.asarray(depth)
        if depth.ndim != 2:
            raise ValueError("Depth must be a 2-D map of optical-axis depths in meters")
        measured = sample_depth(depth, pixels)
        use = valid & np.isfinite(measured) & np.isfinite(z) & (z > 1e-8)
        ratios = np.full(len(first), np.nan)
        ratios[use] = measured[use] / z[use]
        estimates.append(ratios)
    if not estimates:
        return None
    estimates = np.asarray(estimates)
    # One estimate per correspondence even when both frames have valid depth.
    per_point = np.array([np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else np.nan
                          for column in estimates.T])
    values = per_point[np.isfinite(per_point) & (per_point > 0)]
    if len(values) < settings.min_depth_points:
        raise MotionUnavailable("insufficient_valid_depth_for_metric_scale")
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad / median > settings.max_scale_relative_mad:
        raise MotionUnavailable("inconsistent_metric_depth_scale")
    retained = values[np.abs(values - median) <= max(3 * 1.4826 * mad, median * .05)]
    if len(retained) < settings.min_depth_points:
        raise MotionUnavailable("insufficient_consistent_metric_depth")
    return float(np.median(retained))


def validate_metric_motion(first, second, R, t, K_first, K_second, previous_depth, current_depth, settings):
    """Reject poses that cannot align observed metric 3-D points across the pair."""
    if previous_depth is None or current_depth is None:
        return
    z1, z2 = sample_depth(previous_depth, first), sample_depth(current_depth, second)
    valid = np.isfinite(z1) & np.isfinite(z2)
    if valid.sum() < settings.min_depth_points:
        raise MotionUnavailable("insufficient_joint_depth_for_validation")
    X1 = calibrated_bearings(first[valid], K_first) * z1[valid, None]
    X2 = calibrated_bearings(second[valid], K_second) * z2[valid, None]
    residual = np.linalg.norm(X1 @ R.T + t - X2, axis=1)
    tolerance = settings.max_depth_consistency_error_m + settings.max_depth_consistency_relative_error * z2[valid]
    if np.mean(residual <= tolerance) < settings.min_depth_consistency_fraction:
        raise MotionUnavailable("inconsistent_metric_motion")


# Compile/load cached kernels before interactive frame timing when PGD is selected.
# Repeated benchmarks select functions directly and perform their own warm-up.
if FUNDAMENTAL_SOLVER == "PGD":
    warm_up_pgd()
