"""Trajectory errors with one rigid alignment, no scale fitting."""
import numpy as np

def validate_pose(T):
    T = np.asarray(T, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
        raise ValueError("Pose must be a finite homogeneous 4x4 camera-to-world transform")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(R), 1, atol=1e-6):
        raise ValueError("Pose rotation must be a proper orthonormal rotation")
    return T

def errors(estimated, truth):
    """Inputs exclude initialization, include held-pose frames, camera-to-world.

    RPE uses consecutive entries in these post-initialization arrays. ATE is
    computed after a single rotation/translation; metric depth is required for
    meaningful meter-valued errors. Empty RPE series yields None, never zero.
    """
    estimated, truth = np.asarray(estimated), np.asarray(truth)
    if len(estimated) != len(truth) or len(truth) == 0:
        raise ValueError("Nonempty equal-length trajectories required")
    for pose in list(estimated) + list(truth):
        validate_pose(pose)
    x, y = estimated[:, :3, 3], truth[:, :3, 3]
    xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
    covariance = yc.T @ xc / len(x)
    if np.linalg.matrix_rank(covariance) > 0:
        U, _, Vt = np.linalg.svd(covariance)
        signs = np.ones(3)
        signs[-1] = np.linalg.det(U @ Vt)
        R = U @ np.diag(signs) @ Vt
    else:
        R = np.eye(3)
    t = y.mean(axis=0) - R @ x.mean(axis=0)
    aligned = estimated.copy()
    aligned[:, :3, :3] = R @ estimated[:, :3, :3]
    aligned[:, :3, 3] = x @ R.T + t
    position = np.linalg.norm(aligned[:, :3, 3] - y, axis=1)
    translations, rotations = [], []
    for i in range(len(x) - 1):
        a, b, c, d = aligned[i], aligned[i+1], truth[i], truth[i+1]
        ta = a[:3, :3].T @ (b[:3, 3] - a[:3, 3])
        tg = c[:3, :3].T @ (d[:3, 3] - c[:3, 3])
        translations.append(float(np.linalg.norm(ta - tg)))
        rotation_error = (c[:3, :3].T @ d[:3, :3]).T @ (a[:3, :3].T @ b[:3, :3])
        rotations.append(float(np.degrees(np.arccos(np.clip((np.trace(rotation_error) - 1) / 2, -1, 1)))))
    def rmse(values):
        return float(np.sqrt(np.mean(np.square(values)))) if len(values) else None
    return {"ate_rmse_m": rmse(position), "translation_rpe_rmse_m": rmse(translations),
            "rotation_rpe_rmse_degrees": rmse(rotations)}, position, translations, rotations
