"""Incremental camera pose from adjacent-frame eight-point correspondences."""

from dataclasses import dataclass

import numpy as np

from .EightPointPoseSolver import (
    MotionUnavailable,
    essential_from_fundamental,
    recover_pose,
    robust_fundamental,
    translation_scale,
    unpack_design_matrix,
    validate_metric_motion,
)
from Helpers.shared.camera.CameraExtrinsicStateConverter import state_from_extrinsics


@dataclass(frozen=True)
class EightPointPoseSettings:
    ransac_iterations: int = 96
    ransac_threshold_px: float = 1.0
    min_inlier_fraction: float = 0.5
    min_cheirality_fraction: float = 0.6
    max_reprojection_error_px: float = 2.0
    min_parallax_degrees: float = 0.1
    stationary_threshold_px: float = 0.05
    min_depth_points: int = 6
    max_scale_relative_mad: float = 0.5
    max_depth_consistency_error_m: float = 0.1
    max_depth_consistency_relative_error: float = 0.02
    min_depth_consistency_fraction: float = 0.6
    monocular_translation_scale: float = 1.0  # Arbitrary units when neither depth map is supplied.
    random_seed: int = 7

    def __post_init__(self):
        for name in ("ransac_iterations", "min_depth_points", "random_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < (0 if name == "random_seed" else 1):
                raise ValueError(f"Invalid {name}")
        for name in ("ransac_threshold_px", "max_reprojection_error_px", "min_parallax_degrees",
                     "stationary_threshold_px", "max_scale_relative_mad", "monocular_translation_scale",
                     "max_depth_consistency_error_m", "max_depth_consistency_relative_error"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("min_inlier_fraction", "min_cheirality_fraction", "min_depth_consistency_fraction"):
            if not np.isfinite(getattr(self, name)) or not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")


def validate_intrinsic(K):
    K = np.array(K, dtype=np.float64, copy=True)
    if (K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0
            or not np.allclose(K[2], [0, 0, 1]) or abs(np.linalg.det(K)) < 1e-12):
        raise ValueError("K must be a finite, invertible 3x3 pinhole camera intrinsic matrix")
    return K


class EightPointCameraPoseEstimator:
    """Initialize once from frame-zero ground-truth world-to-camera R/t and K.

    get_delR_delt(A) accepts the tracker's raw adjacent-frame matrix. Relative
    motion maps previous-camera coordinates into current-camera coordinates:
    X_current = delR @ X_previous + delt. Accumulated R/t retain the same
    OpenCV world-to-camera convention as recorded extrinsics.

    RGB alone has unknown metric translation scale. Optional previous/current
    depth maps recover it; otherwise monocular_translation_scale sets arbitrary
    step units. Unreliable/degenerate frames hold the prior pose and return I,0.
    Ground truth after construction is never used by this estimator.
    """

    def __init__(self, initial_R, initial_t, K, *, settings=None):
        state_from_extrinsics(initial_R, initial_t)  # Validate before storing.
        self.R = np.array(initial_R, dtype=np.float64, copy=True)
        self.t = np.array(initial_t, dtype=np.float64, copy=True)
        self.K = validate_intrinsic(K)
        self.settings = settings or EightPointPoseSettings()
        self._rng = np.random.default_rng(self.settings.random_seed)
        self.last_status = "initialized"
        self.last_inlier_count = 0
        self.last_translation_is_metric = False

    def get_delR_delt(self, A, *, previous_depth=None, current_depth=None, K_current=None):
        """Estimate/compose one frame step; optional depth maps use processing pixels."""
        first, second = unpack_design_matrix(A)
        current_K = self.K.copy() if K_current is None else validate_intrinsic(K_current)
        self.last_inlier_count = 0
        self.last_translation_is_metric = False
        try:
            # 1. Reject missing or stationary image measurements.
            if len(first) < 8:
                raise MotionUnavailable("insufficient_correspondences")
            if np.max(np.linalg.norm(second - first, axis=1)) < self.settings.stationary_threshold_px:
                raise MotionUnavailable("stationary")
            # 2. Condition pixels, solve the eight-point system, reject outliers, refit F.
            F, inliers = robust_fundamental(first, second, self.settings, self._rng)
            self.last_inlier_count = int(inliers.sum())
            first, second = first[inliers], second[inliers]
            # 3. Calibrate F to E and enforce the essential-matrix singular values.
            E = essential_from_fundamental(F, self.K, current_K)
            # 4. Decompose E; disambiguate R/t by cheirality, reprojection, and parallax.
            delR, direction, xyz, valid = recover_pose(E, first, second, self.K, current_K, self.settings)
            # 5. Recover metric translation scale from depth when supplied.
            scale = translation_scale(first, second, xyz, delR, direction, valid,
                                      previous_depth, current_depth, self.settings)
            metric = scale is not None
            if scale is None:
                scale = self.settings.monocular_translation_scale
            delt = direction * scale
            validate_metric_motion(first, second, delR, delt, self.K, current_K,
                                  previous_depth, current_depth, self.settings)
            # 6. Compose world-to-camera extrinsics in the correct order.
            self.R, self.t = delR @ self.R, delR @ self.t + delt
            self.last_translation_is_metric = metric
            self.last_status = "updated_metric" if self.last_translation_is_metric else "updated_monocular_scale"
            return delR.copy(), delt.copy()
        except (MotionUnavailable, np.linalg.LinAlgError) as problem:
            self.last_status = str(problem)
            return np.eye(3), np.zeros(3)
        finally:
            # Even a rejected pair advances the frame calibration, never bridge a lost pair.
            self.K = current_K

    def getPredictedExtrinsic(self):
        """MuJoCo-style camera state: world center, camera-to-world [w,x,y,z]."""
        return state_from_extrinsics(self.R, self.t, camera_convention="mujoco")
