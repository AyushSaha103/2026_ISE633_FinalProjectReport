"""Individual geometry steps for calibrated, robust eight-point motion estimation."""

import numpy as np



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


def sampson_errors(F, first, second):
    p1 = np.column_stack((first, np.ones(len(first))))
    p2 = np.column_stack((second, np.ones(len(second))))
    Fp1, Ftp2 = p1 @ F.T, p2 @ F
    numerator = np.sum(p2 * Fp1, axis=1) ** 2
    denominator = (Fp1[:, :2] ** 2).sum(axis=1) + (Ftp2[:, :2] ** 2).sum(axis=1)
    return np.divide(numerator, denominator, out=np.full(len(first), np.inf), where=denominator > 1e-20)


def robust_fundamental(first, second, settings, rng, solver):
    """Eight-point RANSAC followed by an all-consensus-points refit."""
    best_mask, best_score = None, (-1, -np.inf)
    required = max(8, int(np.ceil(settings.min_inlier_fraction * len(first))))
    for attempt in range(settings.ransac_iterations + 1):
        indices = np.arange(len(first)) if attempt == 0 else rng.choice(len(first), 8, replace=False)
        try:
            F = solve_fundamental(first[indices], second[indices], solver)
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
    F = solve_fundamental(first[best_mask], second[best_mask], solver)
    mask = sampson_errors(F, first, second) <= settings.ransac_threshold_px ** 2
    if mask.sum() < required:
        raise MotionUnavailable("unstable_epipolar_consensus")
    F = solve_fundamental(first[mask], second[mask], solver)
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
    R1, R2, direction = decompose_essential(E)
    P1 = np.column_stack((np.eye(3), np.zeros(3)))
    best = None
    for R in (R1, R2):
        for t in (direction.ravel(), -direction.ravel()):
            homogeneous = triangulate(P1, np.column_stack((R, t)), rays1[:, :2], rays2[:, :2])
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


def solve_fundamental(first, second, solver):
    """Normalize, call the selected objective solver, impose rank two, unnormalize."""
    if len(first) < 8:
        raise MotionUnavailable("insufficient_correspondences")
    p1, T1 = normalize_points(first)
    p2, T2 = normalize_points(second)
    answer = solver(np.ascontiguousarray(design_matrix(p1, p2)))
    if not answer.usable:
        raise MotionUnavailable(answer.status)
    # A max-update PGD estimate is used without replacement and its status is
    # separately counted by the runner. Never fall back to eigen/SVD for f.
    F = answer.f.reshape(3, 3)
    U, values, Vt = np.linalg.svd(F)
    values[-1] = 0
    F = T2.T @ (U @ np.diag(values) @ Vt) @ T1
    return F / np.linalg.norm(F)


def decompose_essential(E):
    """Standard four-candidate decomposition; proper rotations only."""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U[:, -1] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[-1] *= -1
    W = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    return U @ W @ Vt, U @ W.T @ Vt, U[:, 2:3]


def triangulate(P1, P2, first, second):
    """Batched homogeneous DLT in calibrated coordinates; no truth used."""
    systems = np.stack([first[:, 0, None] * P1[2] - P1[0],
                        first[:, 1, None] * P1[2] - P1[1],
                        second[:, 0, None] * P2[2] - P2[0],
                        second[:, 1, None] * P2[2] - P2[1]], axis=1)
    _, _, vt = np.linalg.svd(systems)
    return vt[:, -1, :]
