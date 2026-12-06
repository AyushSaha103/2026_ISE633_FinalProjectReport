"""Unit-sphere least-squares solvers for finite N-by-9 matrices."""
from dataclasses import dataclass
import numpy as np
from . import pgd

METHODS = ("KKT", "SVD", "PGD")

@dataclass(frozen=True)
class SolverConfig:
    tolerance: float = 1e-10
    max_updates: int = 256
    rank_tolerance: float = 1e-8
    shift: float = 1e-6
    initial_seed: int = 42
    backend: str = "auto"

    def __post_init__(self):
        for key in ("tolerance", "rank_tolerance", "shift"):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.max_updates < 0 or self.initial_seed < 0:
            raise ValueError("max_updates and initial_seed must be nonnegative")
        if self.backend not in ("auto", "python", "numba"):
            raise ValueError("backend must be auto, python, or numba")
        if self.backend == "numba" and not pgd.NUMBA_AVAILABLE:
            raise RuntimeError("Numba is not installed. Install the [fast] extra or select --backend python.")

    @property
    def resolved_backend(self):
        return "numba" if pgd.NUMBA_AVAILABLE and self.backend != "python" else "python"

@dataclass
class Solution:
    f: np.ndarray
    status: str
    updates: int = 0
    restarts: int = 0
    residual: float = float("nan")

    @property
    def usable(self):
        return self.status in ("ok", "converged", "max_updates")

class Solver:
    """One solver instance; initialization is outside the measured call."""
    def __init__(self, method, config=None):
        if method not in METHODS:
            raise ValueError(f"Unknown solver: {method}")
        self.method = method
        self.config = config or SolverConfig()
        self.initial = np.random.default_rng(self.config.initial_seed).standard_normal(9)
        self.initial /= np.linalg.norm(self.initial)
        self.pgd_nonconvergence_calls = 0

    def __call__(self, A):
        if A.ndim != 2 or A.shape[1] != 9 or A.dtype != np.float64:
            raise ValueError("Solver input must be a float64 N-by-9 array")
        if A.shape[0] < 8:
            return Solution(self.initial.copy(), "insufficient_rows")
        if not np.isfinite(A).all():
            raise ValueError("Matrix contains nonfinite values")
        if not np.any(A):
            return Solution(self.initial.copy(), "rank_deficient")
        if self.method == "PGD":
            c = self.config
            core = pgd.PYTHON_CORE if self.config.resolved_backend == "python" else pgd._pgd_core
            f, steps, residual, restarts, rank_ok, converged = core(
                A, self.initial, c.tolerance, c.max_updates, c.rank_tolerance, c.shift)
            status = "rank_deficient" if not rank_ok else "converged" if converged else "max_updates"
            self.pgd_nonconvergence_calls += int(status == "max_updates")
            return Solution(f, status, int(steps), int(restarts), float(residual))
        if self.method == "SVD":
            _, singular, vt = np.linalg.svd(A, full_matrices=(len(A) == 8))
            if singular[0] == 0 or singular[7] < singular[0] * self.config.rank_tolerance:
                return Solution(self.initial.copy(), "rank_deficient")
            return Solution(vt[-1].copy(), "ok")
        values, vectors = np.linalg.eigh(A.T @ A)
        # The Gram test uses a machine-precision eigenvalue threshold, as in the
        # recovered implementation; it is not identical to the other rank guards.
        threshold = 9 * np.finfo(np.float64).eps * values[-1]
        if values[-1] <= 0 or values[1] <= threshold:
            return Solution(self.initial.copy(), "rank_deficient")
        return Solution(vectors[:, 0].copy(), "ok")

def diagnostics(A, result):
    f = result.f
    objective = float(np.dot(A @ f, A @ f))
    M = A.T @ A
    scale = float(np.linalg.norm(M, "fro"))
    residual = float(np.linalg.norm(M @ f - objective * f) / scale) if scale else 0.0
    return {"objective": objective, "unit_error": abs(float(np.linalg.norm(f)) - 1.0),
            "stationarity_residual": residual, "status": result.status,
            "updates": result.updates, "restarts": result.restarts}

def warmup(config):
    """Compile before timing/profiling; cover the 8-row and tall SVD paths."""
    rng = np.random.default_rng(0)
    for n in (8, 12):
        A = np.ascontiguousarray(rng.standard_normal((n, 9)))
        for method in METHODS:
            Solver(method, config)(A)
