"""Solvers for Rayleigh quotient minimization: min ||A f||_2^2 subject to ||f||_2 = 1."""

from __future__ import annotations

import numpy as np
from scipy import linalg


def solve_kkt(A: np.ndarray, v0: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Solve min_{||f||_2=1} ||A f||_2^2 via KKT normal-matrix eigendecomposition."""
    n, m = A.shape
    if n == 0:
        f = v0.copy() if v0 is not None else np.ones(m, dtype=A.dtype)
        return f / np.linalg.norm(f), 0

    M = A.T @ A
    _, vecs = linalg.eigh(M, driver="evd")
    f = vecs[:, 0]
    f = f / np.linalg.norm(f)
    return f, 0


def solve_svd(A: np.ndarray, v0: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Solve min_{||f||_2=1} ||A f||_2^2 via SVD with nullspace projection for wide A."""
    n, m = A.shape
    if n == 0:
        f = v0.copy() if v0 is not None else np.ones(m, dtype=A.dtype)
        return f / np.linalg.norm(f), 0

    _, s, Vt = linalg.svd(A, full_matrices=False, lapack_driver="gesdd")
    if n >= m:
        f = Vt[-1]
        return f / np.linalg.norm(f), 0

    # Wide matrix (n < m): project shared seeded vector out of the numerical row space.
    tol = max(n, m) * np.finfo(A.dtype).eps * (s[0] if s.size else 1.0)
    rank = int(np.sum(s > tol))
    basis = Vt[:rank]
    seed_vec = v0.copy() if v0 is not None else np.ones(m, dtype=A.dtype)
    if rank > 0:
        f = seed_vec - basis.T @ (basis @ seed_vec)
    else:
        f = seed_vec
    norm = np.linalg.norm(f)
    if norm <= 1e-15:
        # Fallback if seed_vec happens to lie almost entirely in the row space.
        _, _, Vt_full = linalg.svd(A, full_matrices=True, lapack_driver="gesdd")
        f = Vt_full[-1]
        norm = np.linalg.norm(f)
    return f / norm, 0


def solve_pgd(
    A: np.ndarray, v0: np.ndarray | None = None, iterations: int = 300
) -> tuple[np.ndarray, int]:
    """Solve min_{||f||_2=1} ||A f||_2^2 via fixed-budget normalized PGD on M = A^T A."""
    n, m = A.shape
    f = v0.copy() if v0 is not None else np.ones(m, dtype=A.dtype)
    f = f / np.linalg.norm(f)
    if n == 0:
        return f, 0

    M = A.T @ A
    m_inf = float(np.linalg.norm(M, ord=np.inf))
    if m_inf == 0.0:
        return f, 0

    alpha = 0.45 / m_inf
    for _ in range(iterations):
        f = f - 2.0 * alpha * (M @ f)
        f = f / np.linalg.norm(f)
    return f, iterations
