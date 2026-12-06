def solve_fundamental_pgd(first, second):
    """Fixed-step accelerated PGD; same inputs and output as solve_fundamental.

    Requires: python -m pip install numba
    Uses your existing normalize_points, design_matrix, and MotionUnavailable.
    All PGD helpers are nested here. Compiled functions are retained on this
    function object so later calls do not recreate them. The first valid call
    includes compilation time; make one representative call before timing.
    No Armijo backtracking. KKT stopping checks stationarity, not globality.
    """
    import numpy as np

    tol = 1e-5
    max_iter = 5_000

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
    if not hasattr(solve_fundamental_pgd, "_compiled_solver"):
        from numba import njit

        @njit(cache=False)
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


        @njit(cache=False)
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


        @njit(cache=False)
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

        solve_fundamental_pgd._compiled_solver = _pgd_fixed_step

    f, iterations, residual, converged = solve_fundamental_pgd._compiled_solver(
        scaled_AtA, initial, tol, max_iter
    )
    if not converged:
        raise MotionUnavailable("pgd_did_not_converge")

    # Rank-two enforcement remains the same as in the original function.
    U, values, Vt = np.linalg.svd(f.reshape(3, 3))
    values[-1] = 0.0
    F = T2.T @ (U @ np.diag(values) @ Vt) @ T1
    return F / np.linalg.norm(F)
